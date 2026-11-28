"""Tower reference of a real Kimi K2.5 / K2.6 mmproj (issue #169): transformers' native kimi_k25 vision tower and projector in float32 on the
mmproj's own weights, on the pixels of MoonViT's processor (as kimi_vision_reference.py: navit_resize_image, PIL bicubic, black padding to whole
28-pixel units, (x / 255 - 0.5) / 0.5).

The GGUF tensors are written back into the published checkpoint layout (fused wqkv, q / k rows returned from llama.cpp's split order to MoonViT's
complex-pair order by inverting KimiK25Model.permute of llama.cpp's converter, norm0 / norm1, mlp.fc0 / fc1, wo, mm_projector.{pre_norm,proj.0,proj.2})
and loaded with from_pretrained, so transformers' own weight conversion (unfused q / k / v, PermuteForRope) runs on them. The text model is a
one-layer stand-in of the release's width (its weights stay random; only the image features are computed).

    python kimi_k25_gguf_vision_reference.py <llama.cpp source> <mmproj.gguf> <out prefix> <image.png>... [--limit P] [--check <vision.safetensors>]

Writes <out prefix><png stem without its extension>.bin per image (int32 rows, int32 width, rows x width float32, as mtmd_image_embeddings.c).
--check compares the rebuilt wqkv / patch / position tensors with the release's own bf16 vision tensors (e.g. fetched with HTTP range requests).
"""
import argparse
import json
import math
import os
import sys
import tempfile

import numpy as np
import torch
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("llama")
ap.add_argument("mmproj")
ap.add_argument("prefix")
ap.add_argument("images", nargs="+")
ap.add_argument("--limit", type=int, default=16384)
ap.add_argument("--check")
args = ap.parse_args()
sys.path.insert(0, os.path.join(args.llama, "gguf-py"))
import gguf  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import Kimi_K25ForConditionalGeneration  # noqa: E402

reader = gguf.GGUFReader(args.mmproj)
fields = {k: f.contents() for k, f in reader.fields.items() if k.startswith("clip.")}
assert fields["clip.projector_type"] == "kimik25", fields["clip.projector_type"]
t = {x.name: torch.from_numpy(np.array(x.data, dtype=np.float32)).reshape([int(d) for d in reversed(x.shape)]) for x in reader.tensors}
hidden = int(fields["clip.vision.embedding_length"])
heads = int(fields["clip.vision.attention.head_count"])
layers = int(fields["clip.vision.block_count"])
ff = int(fields["clip.vision.feed_forward_length"])
text_hidden = int(fields["clip.vision.projection_dim"])
grid_h, grid_w = t["v.position_embd.weight"].shape[:2]


def unpermute(w):
    # Inverse of llama.cpp's KimiK25Model.permute: per head [2, D/4, 2] (split halves) -> [D/4, 2, 2] (complex pairs of (column, row)).
    out_dim = w.shape[0]
    hd = out_dim // heads
    return w.reshape(heads, 2, hd // 4, 2, *w.shape[1:]).transpose(1, 2).reshape(w.shape)


def original_wqkv(w):
    n = w.shape[0] // 3
    return torch.cat([unpermute(w[:n]), unpermute(w[n:2 * n]), w[2 * n:]])


state = {"vision_tower.patch_embed.proj.weight": t["v.patch_embd.weight"], "vision_tower.patch_embed.proj.bias": t["v.patch_embd.bias"],
         "vision_tower.patch_embed.pos_emb.weight": t["v.position_embd.weight"],
         "vision_tower.encoder.final_layernorm.weight": t["v.post_ln.weight"], "vision_tower.encoder.final_layernorm.bias": t["v.post_ln.bias"],
         "mm_projector.pre_norm.weight": t["mm.input_norm.weight"], "mm_projector.pre_norm.bias": t["mm.input_norm.bias"],
         "mm_projector.proj.0.weight": t["mm.1.weight"], "mm_projector.proj.0.bias": t["mm.1.bias"],
         "mm_projector.proj.2.weight": t["mm.2.weight"], "mm_projector.proj.2.bias": t["mm.2.bias"]}
for il in range(layers):
    g, p = f"v.blk.{il}.", f"vision_tower.encoder.blocks.{il}."
    for kind in ("weight", "bias"):
        state[p + "wqkv." + kind] = original_wqkv(t[g + "attn_qkv." + kind])
        state[p + "wo." + kind] = t[g + "attn_out." + kind]
        state[p + "norm0." + kind] = t[g + "ln1." + kind]
        state[p + "norm1." + kind] = t[g + "ln2." + kind]
        state[p + "mlp.fc0." + kind] = t[g + "ffn_up." + kind]
        state[p + "mlp.fc1." + kind] = t[g + "ffn_down." + kind]

if args.check:
    from safetensors.torch import load_file
    release = load_file(args.check)
    worst = 0.0
    for k, v in state.items():
        r = release[k].float().reshape(v.shape)
        rel = ((v - r).norm() / r.norm()).item()
        worst = max(worst, rel)
        if rel > 1e-2:
            print(f"check: {k} differs from the release by {rel:.3e} relative")
    print(f"check: {len(state)} tensors, worst relative difference to the release {worst:.3e} (f16 rounding of bf16 is ~1e-3 at most)")

work = tempfile.mkdtemp()
save_file({k: v.contiguous() for k, v in state.items()}, os.path.join(work, "model.safetensors"), metadata={"format": "pt"})
vision = dict(patch_size=14, pos_emb_height=grid_h, pos_emb_width=grid_w, num_attention_heads=heads, num_hidden_layers=layers, hidden_size=hidden,
              intermediate_size=ff, rope_parameters={"rope_type": "axial", "rope_theta": 10000.0}, merge_kernel_size=[2, 2])
text = dict(model_type="deepseek_v3", vocab_size=1032, hidden_size=text_hidden, intermediate_size=64, moe_intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, q_lora_rank=32, kv_lora_rank=32, qk_nope_head_dim=16, qk_rope_head_dim=8, v_head_dim=16,
            n_routed_experts=2, num_experts_per_tok=1, n_group=1, topk_group=1, first_k_dense_replace=1, max_position_embeddings=256)
json.dump(dict(architectures=["KimiK25ForConditionalGeneration"], model_type="kimi_k25", vision_config=vision, text_config=text,
               projection_hidden_size=hidden, projection_layer_norm_eps=float(fields.get("clip.vision.attention.layer_norm_epsilon", 1e-5)),
               tie_word_embeddings=False, dtype="float32"), open(os.path.join(work, "config.json"), "w"))
model = Kimi_K25ForConditionalGeneration.from_pretrained(work, dtype=torch.float32, attn_implementation="eager").eval()
loaded = {k for k in model.state_dict() if "vision_tower" in k or "mm_projector" in k}
print(f"loaded {len(loaded)} tower / projector tensors through transformers' conversion")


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
    nw, nh, pw, ph = navit_resize_image(w, h, 14, 2, args.limit, 512)
    if (nw, nh) != (w, h):
        image = image.resize((nw, nh), resample=Image.Resampling.BICUBIC)
    pixels = np.pad(np.asarray(image), ((0, ph), (0, pw), (0, 0)), mode="constant", constant_values=0).astype(np.float32) / 255
    pixels = (pixels - 0.5) / 0.5
    H, W = pixels.shape[:2]
    gh, gw = H // 14, W // 14
    pv = torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1).reshape(3, gh, 14, gw, 14).transpose(1, 3, 0, 2, 4)).reshape(gh * gw, 3, 14, 14))
    with torch.no_grad():
        rows = torch.cat(list(model.model.get_image_features(pv, torch.tensor([[1, gh, gw]])).pooler_output)).numpy()
    out = args.prefix + os.path.splitext(os.path.basename(png))[0] + ".bin"
    with open(out, "wb") as f:
        np.array(rows.shape, dtype=np.int32).tofile(f)
        np.ascontiguousarray(rows, dtype=np.float32).tofile(f)
    print(f"{png}: {w}x{h} -> {nw}x{nh} + pad {pw}x{ph}: {rows.shape[0]} rows of {rows.shape[1]} -> {out}")
