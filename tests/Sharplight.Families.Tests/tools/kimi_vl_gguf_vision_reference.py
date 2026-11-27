"""Kimi-VL tower reference on a real kimivl mmproj's own weights (issue #131): Kimi-VL-A3B's remote MoonViT code (MoonVitPretrainedModel,
KimiVLMultiModalProjector from modeling_kimi_vl.py in $TINY_SOURCE_DIR/kimivl; run it sandboxed like the other remote-code tools) in float32 with
the weights read back from the GGUF (q / k / v fused into wqkv again: llama.cpp's converter leaves their rows in MoonViT's complex-rope order),
on the pixels of KimiVLImageProcessor (down-scaled with PIL bicubic only beyond <patch limit> patches, black padding to whole 28-pixel units).

    python kimi_vl_gguf_vision_reference.py <llama.cpp source> <mmproj.gguf> <image.png> <out.bin> [<patch limit, default 4096>]

Output: int32 rows, int32 width, rows × width float32 (as mtmd_image_embeddings.c).
"""
import importlib, math, os, shutil, sys, tempfile

import numpy as np
import torch
from PIL import Image

llama, mmproj, png, out = sys.argv[1:5]
limit = int(sys.argv[5]) if len(sys.argv) > 5 else 4096
sys.path.insert(0, os.path.join(llama, "gguf-py"))
import gguf  # noqa: E402

import transformers.utils.import_utils as iu  # noqa: E402
iu.is_torch_fx_available = lambda: False   # removed in transformers 5; the remote code only imports it
work = tempfile.mkdtemp()
shutil.copytree(os.path.join(os.environ["TINY_SOURCE_DIR"], "kimivl"), os.path.join(work, "kimivl_remote"), ignore=shutil.ignore_patterns("*.model", "*.json", "*.jinja"))
open(os.path.join(work, "kimivl_remote", "__init__.py"), "w").close()
sys.path.insert(0, work)
remote = importlib.import_module("kimivl_remote.modeling_kimi_vl")
remote_config = importlib.import_module("kimivl_remote.configuration_kimi_vl")

reader = gguf.GGUFReader(mmproj)
fields = {k: f.parts[f.data[0]][0] for k, f in reader.fields.items() if k.startswith("clip.vision.") and f.data and len(f.data) == 1}
t = {x.name: torch.from_numpy(np.array(x.data, dtype=np.float32)).reshape([int(d) for d in reversed(x.shape)]) for x in reader.tensors}
hidden = int(fields["clip.vision.embedding_length"])
heads = int(fields["clip.vision.attention.head_count"])
layers = int(fields["clip.vision.block_count"])
side = int(round(math.sqrt(t["v.position_embd.weight"].shape[0])))
vcfg = remote_config.MoonViTConfig(patch_size=14, num_attention_heads=heads, num_hidden_layers=layers, hidden_size=hidden,
                                   intermediate_size=int(fields["clip.vision.feed_forward_length"]), init_pos_emb_height=side, init_pos_emb_width=side,
                                   merge_kernel_size=[2, 2])
vcfg._attn_implementation = "eager"
tower = remote.MoonVitPretrainedModel(vcfg).eval()
state = {"patch_embed.proj.weight": t["v.patch_embd.weight"], "patch_embed.proj.bias": t["v.patch_embd.bias"],
         "patch_embed.pos_emb.weight": t["v.position_embd.weight"].reshape(side, side, hidden),
         "encoder.final_layernorm.weight": t["v.post_ln.weight"], "encoder.final_layernorm.bias": t["v.post_ln.bias"]}
for il in range(layers):
    g, p = f"v.blk.{il}.", f"encoder.blocks.{il}."
    for kind in ("weight", "bias"):
        state[p + "wqkv." + kind] = torch.cat([t[g + "attn_q." + kind], t[g + "attn_k." + kind], t[g + "attn_v." + kind]])
        state[p + "wo." + kind] = t[g + "attn_out." + kind]
        state[p + "norm0." + kind] = t[g + "ln1." + kind]
        state[p + "norm1." + kind] = t[g + "ln2." + kind]
        state[p + "mlp.fc0." + kind] = t[g + "ffn_up." + kind]
        state[p + "mlp.fc1." + kind] = t[g + "ffn_down." + kind]
tower.load_state_dict(state, strict=True)
text_hidden = t["mm.2.weight"].shape[0]
kcfg = remote_config.KimiVLConfig(vision_config=dict(hidden_size=hidden, merge_kernel_size=[2, 2]), text_config=dict(hidden_size=text_hidden))
projector = remote.KimiVLMultiModalProjector(kcfg).eval()
projector.load_state_dict({"pre_norm.weight": t["mm.input_norm.weight"], "pre_norm.bias": t["mm.input_norm.bias"], "linear_1.weight": t["mm.1.weight"],
                           "linear_1.bias": t["mm.1.bias"], "linear_2.weight": t["mm.2.weight"], "linear_2.bias": t["mm.2.bias"]}, strict=True)

# KimiVLImageProcessor.rescale + to_tensor + normalize + patchify.
image = Image.open(png).convert("RGB")
w, h = image.size
if (w // 14) * (h // 14) > limit:
    scale = math.sqrt(limit / ((w // 14) * (h // 14)))
    image = image.resize((int(w * scale), int(h * scale)), Image.Resampling.BICUBIC)
w, h = image.size
pixels = np.zeros(((h + 27) // 28 * 28, (w + 27) // 28 * 28, 3), dtype=np.float32)
pixels[:h, :w] = np.asarray(image, dtype=np.float32) / 255
pixels = (pixels - 0.5) / 0.5
H, W = pixels.shape[:2]
gh, gw = H // 14, W // 14
pv = torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1).reshape(3, gh, 14, gw, 14).transpose(1, 3, 0, 2, 4)).reshape(gh * gw, 3, 14, 14))
with torch.no_grad():
    rows = projector(tower(pv, torch.tensor([[gh, gw]]))).numpy()
with open(out, "wb") as f:
    np.array(rows.shape, dtype=np.int32).tofile(f)
    rows.astype(np.float32).tofile(f)
print(f"{png}: {W}x{H} padded, {rows.shape[0]} rows of {rows.shape[1]}")
