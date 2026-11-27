"""Tower reference for a real MiniCPM-V perceiver-resampler mmproj (llama.cpp's legacy converter, projector type "resampler") from openbmb's remote code
on exactly that file's weights (float32, CPU).

Usage: python minicpmv_resampler_vision_reference.py <release code dir> <mmproj.gguf> <image.png> <out.json>

<release code dir> holds the release's .py files, config.json, preprocessor_config.json and tokenizer files (no weights; e.g. openbmb/MiniCPM-V-4_5,
MiniCPM-o-2_6 for the gated MiniCPM-V-2_6, MiniCPM-V-4, MiniCPM-Llama3-V-2_5). llama.cpp's gguf-py must be on PYTHONPATH. The image goes through the
release's MiniCPMVImageProcessor (llava-uhd slicing, PIL bicubic); every view runs through the tower (modeling_navit_siglip's SiglipVisionTransformer,
or transformers' Idefics2VisionTransformer for 2.5, whose packed views it reads as one row of patches) and the resampler on its own: the 2.5 remote
code batches views of different sizes and then attends over the padding (its patch mask covers whole rows), which this reference leaves out.
The mmproj's resampler.proj may be divided by the text model's scale_emb (MiniCPM-V 4.0; llama.cpp's surgery), so the embeddings are the file's.
Writes the embeddings (all views in order), the view sizes, the slice grid and the processor's image placeholder (image rows as <unk>), as text
and as the release tokenizer's ids (the GGUF's tokenizer encodes it alike for the BPE releases; MiniCPM-V 4.0's legacy SentencePiece tokenizer
writes a '▁' after every special token, which its GGUF's tokenizer, add_space_prefix false, does not).
"""
import importlib
import json
import sys

import gguf
import numpy as np
import torch
from PIL import Image

code, mmproj, image_path, out = sys.argv[1:5]
sys.path.insert(0, code)
config = json.load(open(f"{code}/config.json"))
pre = json.load(open(f"{code}/preprocessor_config.json"))
tensors = {t.name: torch.from_numpy(np.array(t.data).astype(np.float32).reshape([int(x) for x in reversed(t.shape)])) for t in gguf.GGUFReader(mmproj).tensors}
reader = gguf.GGUFReader(mmproj)
version = int(reader.fields["clip.minicpmv_version"].parts[-1][0]) if "clip.minicpmv_version" in reader.fields else 2

vc = dict(config["vision_config"])
vc["num_hidden_layers"] = 1 + max(int(n.split(".")[2]) for n in tensors if n.startswith("v.blk."))
idefics = vc.get("model_type", "").startswith("idefics2")
if idefics:
    from transformers.models.idefics2.modeling_idefics2 import Idefics2VisionConfig, Idefics2VisionTransformer
    cfg = Idefics2VisionConfig(**vc)
    cfg._attn_implementation = "eager"
    tower = Idefics2VisionTransformer(cfg)
else:
    navit = importlib.import_module("modeling_navit_siglip")
    cfg = navit.SiglipVisionConfig(**vc)
    cfg._attn_implementation = "eager"
    tower = navit.SiglipVisionTransformer(cfg)
resampler_module = importlib.import_module("resampler")
embed = tensors["resampler.query"].shape[1]
resampler = resampler_module.Resampler(num_queries=tensors["resampler.query"].shape[0], embed_dim=embed, num_heads=embed // 128, kv_dim=vc["hidden_size"],
                                       adaptive=True)
tower.eval()
resampler.eval()


def put(param, value):
    with torch.no_grad():
        param.copy_(value.reshape(param.shape))


e = tower.embeddings
put(e.patch_embedding.weight, tensors["v.patch_embd.weight"])
put(e.patch_embedding.bias, tensors["v.patch_embd.bias"])
put(e.position_embedding.weight, tensors["v.position_embd.weight"])
for i, layer in enumerate(tower.encoder.layers):
    b = f"v.blk.{i}."
    for mod, name in ((layer.layer_norm1, "ln1"), (layer.layer_norm2, "ln2"), (layer.self_attn.q_proj, "attn_q"), (layer.self_attn.k_proj, "attn_k"),
                      (layer.self_attn.v_proj, "attn_v"), (layer.self_attn.out_proj, "attn_out")):
        put(mod.weight, tensors[b + name + ".weight"])
        put(mod.bias, tensors[b + name + ".bias"])
    # The legacy converter names fc1 ffn_down and fc2 ffn_up; take them by shape.
    up, down = sorted((b + "ffn_up", b + "ffn_down"), key=lambda n: tensors[n + ".weight"].shape[0] == vc["hidden_size"])
    for mod, name in ((layer.mlp.fc1, up), (layer.mlp.fc2, down)):
        put(mod.weight, tensors[name + ".weight"])
        put(mod.bias, tensors[name + ".bias"])
put(tower.post_layernorm.weight, tensors["v.post_ln.weight"])
put(tower.post_layernorm.bias, tensors["v.post_ln.bias"])
put(resampler.query, tensors["resampler.query"])
put(resampler.kv_proj.weight, tensors["resampler.kv.weight"])
put(resampler.attn.in_proj_weight, torch.cat([tensors[f"resampler.attn.{x}.weight"] for x in "qkv"]))
put(resampler.attn.in_proj_bias, torch.cat([tensors[f"resampler.attn.{x}.bias"] for x in "qkv"]))
put(resampler.attn.out_proj.weight, tensors["resampler.attn.out.weight"])
put(resampler.attn.out_proj.bias, tensors["resampler.attn.out.bias"])
for x in ("q", "kv", "post"):
    put(getattr(resampler, f"ln_{x}").weight, tensors[f"resampler.ln_{x}.weight"])
    put(getattr(resampler, f"ln_{x}").bias, tensors[f"resampler.ln_{x}.bias"])
put(resampler.proj, tensors["resampler.proj.weight"].T)

processing = importlib.import_module("image_processing_minicpmv")
processor = processing.MiniCPMVImageProcessor(**{k: v for k, v in pre.items() if k not in ("auto_map", "image_processor_type", "processor_class")})
image = Image.open(image_path).convert("RGB")
batch = processor.preprocess(image, return_tensors="pt")
views = batch["pixel_values"][0]
sizes = batch["tgt_sizes"][0]
rows = []
with torch.no_grad():
    for pixels, size in zip(views, sizes):
        h, w = int(size[0]), int(size[1])
        if idefics:
            hidden = tower(pixels[None], patch_attention_mask=torch.ones(1, 1, h * w, dtype=torch.bool)).last_hidden_state
        else:
            hidden = tower(pixels[None], patch_attention_mask=torch.ones(1, 1, h * w, dtype=torch.bool), tgt_sizes=size[None].int()).last_hidden_state
        rows.append(resampler(hidden, size[None].int())[0])
embeddings = torch.cat(rows)
# MiniCPM-Llama3-V 2.5's processor takes the image size only.
grid = processor.get_sliced_grid(image.size, processor.max_slice_nums) if version != 2 else processor.get_sliced_grid(image.size)
placeholder = processor.get_slice_image_placeholder(image.size, 0) if version != 2 else processor.get_slice_image_placeholder(image.size)
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(code, trust_remote_code=True)
result = {
    "version": version, "image_tokens": int(embeddings.shape[0]), "views": [[int(s[0]), int(s[1])] for s in sizes],
    "tile_columns": grid[0] if grid else 0, "tile_rows": grid[1] if grid else 0,
    "placeholder": placeholder, "placeholder_ids": tokenizer(placeholder, add_special_tokens=False).input_ids,
    "embeddings": [round(v, 6) for v in embeddings.reshape(-1).tolist()],
}
with open(out, "w") as f:
    json.dump(result, f)
print("version", version, "views", result["views"], "grid", grid, "tokens", result["image_tokens"])
