"""Float32 tower reference of a real Kimi K3.1 mmproj (issue #169), built from transformers' native kimi_k25 vision modules with K3.1's changes as
the release's config.json and llama.cpp's converter describe them (K3.1 has no public modeling code): RMS norms (eps = float32 machine epsilon, as
nn.RMSNorm without eps, which llama.cpp's converter writes), no biases, attention head_count x head_dim wide (clip.vision.attention.head_dim),
the position grid resampled bilinearly (half pixel, F.interpolate align_corners=False) and patchmergerv2 (in_proj -> exact GELU -> out_proj ->
RMS norm mm.post_norm, eps 1e-5, no pre-norm). The same script with a kimik25 mmproj runs the unchanged K2.5 tower, which checks the weight
handling against kimi_k25_gguf_vision_reference.py (transformers' own loading).

    python kimi_k31_gguf_vision_reference.py <llama.cpp source> <mmproj.gguf> <out prefix> <image.png>... [--limit P]

Writes <out prefix><png stem>.bin (int32 rows, int32 width, rows x width float32, as mtmd_image_embeddings.c).
"""
import argparse
import math
import os
import sys

import numpy as np
import torch
from PIL import Image
from torch import nn

ap = argparse.ArgumentParser()
ap.add_argument("llama")
ap.add_argument("mmproj")
ap.add_argument("prefix")
ap.add_argument("images", nargs="+")
ap.add_argument("--limit", type=int)
args = ap.parse_args()
sys.path.insert(0, os.path.join(args.llama, "gguf-py"))
import gguf  # noqa: E402
from transformers.models.kimi_k25 import modeling_kimi_k25 as mk  # noqa: E402
from transformers.models.kimi_k25.configuration_kimi_k25 import Kimi_K25VisionConfig  # noqa: E402

reader = gguf.GGUFReader(args.mmproj)
fields = {k: f.contents() for k, f in reader.fields.items() if k.startswith("clip.")}
kind = fields["clip.projector_type"]
assert kind in ("kimik25", "kimik31"), kind
k31 = kind == "kimik31"
t = {x.name: torch.from_numpy(np.array(x.data, dtype=np.float32)).reshape([int(d) for d in reversed(x.shape)]) for x in reader.tensors}
hidden = int(fields["clip.vision.embedding_length"])
heads = int(fields["clip.vision.attention.head_count"])
layers = int(fields["clip.vision.block_count"])
ff = int(fields["clip.vision.feed_forward_length"])
head_dim = int(fields.get("clip.vision.attention.head_dim", hidden // heads))
eps = float(fields["clip.vision.attention.layer_norm_epsilon"])
limit = args.limit or int(fields["clip.vision.image_max_pixels"]) // (14 * 14)
grid = t["v.position_embd.weight"].shape[0]

cfg = Kimi_K25VisionConfig(patch_size=14, pos_emb_height=grid, pos_emb_width=grid, num_attention_heads=heads, num_hidden_layers=layers,
                           hidden_size=hidden, intermediate_size=ff, rope_parameters={"rope_type": "axial", "rope_theta": 10000.0}, merge_kernel_size=[2, 2])
cfg.head_dim = head_dim   # read by the axial rope's frequencies
cfg._attn_implementation = "eager"
tower = mk.Kimi_K25VisionModel(cfg).eval()
if k31:
    tower.patch_embed.proj = nn.Conv2d(3, hidden, 14, 14, bias=False)
    tower.patch_embed.pos_emb.interpolation_mode = "bilinear"
    for block in tower.layers:
        block.norm1, block.norm2 = nn.RMSNorm(hidden, eps=eps), nn.RMSNorm(hidden, eps=eps)
        a = block.attn
        a.head_dim, a.scaling = head_dim, head_dim ** -0.5
        a.q_proj, a.k_proj, a.v_proj = (nn.Linear(hidden, heads * head_dim, bias=False) for _ in range(3))
        a.proj = nn.Linear(heads * head_dim, hidden, bias=False)
        block.mlp.fc1, block.mlp.fc2 = nn.Linear(hidden, ff, bias=False), nn.Linear(ff, hidden, bias=False)
    tower.final_layernorm = nn.RMSNorm(hidden, eps=eps)


def to_native(w):
    # llama.cpp's split order (KimiK25Model.permute: per head [D/4, 2, 2] -> [2, D/4, 2]) back to MoonViT's complex pairs, then transformers'
    # PermuteForRope (per head [D/2, 2] -> [2, D/2]).
    rest = w.shape[1:]
    orig = w.reshape(heads, 2, head_dim // 4, 2, *rest).transpose(1, 2).reshape(w.shape)
    return orig.reshape(heads, head_dim // 2, 2, *rest).transpose(1, 2).reshape(w.shape)


state = {"patch_embed.proj.weight": t["v.patch_embd.weight"], "patch_embed.pos_emb.position_embeddings": t["v.position_embd.weight"],
         "final_layernorm.weight": t["v.post_ln.weight"]}
if not k31:
    state.update({"patch_embed.proj.bias": t["v.patch_embd.bias"], "final_layernorm.bias": t["v.post_ln.bias"]})
for il in range(layers):
    g, p = f"v.blk.{il}.", f"layers.{il}."
    for suffix in (("weight",) if k31 else ("weight", "bias")):
        qkv = t[g + "attn_qkv." + suffix]
        n = qkv.shape[0] // 3
        state[p + "attn.q_proj." + suffix] = to_native(qkv[:n])
        state[p + "attn.k_proj." + suffix] = to_native(qkv[n:2 * n])
        state[p + "attn.v_proj." + suffix] = qkv[2 * n:]
        state[p + "attn.proj." + suffix] = t[g + "attn_out." + suffix]
        state[p + "norm1." + suffix] = t[g + "ln1." + suffix]
        state[p + "norm2." + suffix] = t[g + "ln2." + suffix]
        state[p + "mlp.fc1." + suffix] = t[g + "ffn_up." + suffix]
        state[p + "mlp.fc2." + suffix] = t[g + "ffn_down." + suffix]
missing, unexpected = tower.load_state_dict(state, strict=False)
assert not unexpected and all("time_position" in m for m in missing), (missing, unexpected)


def project(x):
    x = x.reshape(x.shape[0], -1)
    if k31:
        x = nn.functional.linear(x, t["mm.1.weight"])
        x = nn.functional.gelu(x)
        x = nn.functional.linear(x, t["mm.2.weight"])
        return nn.functional.rms_norm(x, (x.shape[-1],), t["mm.post_norm.weight"], 1e-5)
    x = nn.functional.layer_norm(x.view(x.shape[0], 4, hidden), (hidden,), t["mm.input_norm.weight"], t["mm.input_norm.bias"], 1e-5).reshape(x.shape[0], -1)
    x = nn.functional.gelu(nn.functional.linear(x, t["mm.1.weight"], t["mm.1.bias"]))
    return nn.functional.linear(x, t["mm.2.weight"], t["mm.2.bias"])


def navit_resize_image(width, height, patch_size, merge_kernel_size, in_patch_limit, patch_limit_on_one_side):
    s1 = math.sqrt(in_patch_limit / (max(1.0, width // patch_size) * max(1.0, height // patch_size)))
    s2 = patch_limit_on_one_side * patch_size / width
    s3 = patch_limit_on_one_side * patch_size / height
    scale = min(1.0, s1, s2, s3)
    new_w, new_h = max(1, int(width * scale)), max(1, int(height * scale))
    new_w = min(new_w, patch_limit_on_one_side * patch_size)
    new_h = min(new_h, patch_limit_on_one_side * patch_size)
    factor = merge_kernel_size * patch_size
    return new_w, new_h, (factor - new_w % factor) % factor, (factor - new_h % factor) % factor


for png in args.images:
    image = Image.open(png).convert("RGB")
    w, h = image.size
    nw, nh, pw, ph = navit_resize_image(w, h, 14, 2, limit, 512)
    if (nw, nh) != (w, h):
        image = image.resize((nw, nh), resample=Image.Resampling.BICUBIC)
    pixels = np.pad(np.asarray(image), ((0, ph), (0, pw), (0, 0)), mode="constant", constant_values=0).astype(np.float32) / 255
    pixels = (pixels - 0.5) / 0.5
    H, W = pixels.shape[:2]
    gh, gw = H // 14, W // 14
    pv = torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1).reshape(3, gh, 14, gw, 14).transpose(1, 3, 0, 2, 4)).reshape(gh * gw, 3, 14, 14))
    with torch.no_grad():
        rows = project(tower(pv, torch.tensor([[1, gh, gw]])).pooler_output).numpy()
    out = args.prefix + os.path.splitext(os.path.basename(png))[0] + ".bin"
    with open(out, "wb") as f:
        np.array(rows.shape, dtype=np.int32).tofile(f)
        np.ascontiguousarray(rows, dtype=np.float32).tofile(f)
    print(f"{png}: {w}x{h} -> {nw}x{nh} + pad {pw}x{ph}: {rows.shape[0]} rows of {rows.shape[1]} -> {out}")
