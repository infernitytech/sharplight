"""transformers reference for MiniCPM-V 4.6 / 4.7 (openbmb/MiniCPM-V-4.6, openbmb/MiniCPM-V-4.7-1B; float32, CPU) on an image file, with the prompt of the GGUF's chat template.

Usage: python minicpmv_reference.py <MiniCPM-V-4.6 or 4.7 dir> <image.png> <out.json> [--new-tokens N] [--mmproj <mmproj.gguf>] [--4x]

The image goes through MiniCPMV4_6Processor with the PIL image processor (the overview, then the llava-uhd slices, <image_id>0</image_id> and the <image> / <slice> layout).
The prompt is what the GGUF's template renders for "<|image_pad|>Describe this image." (llama-mtmd-cli's marker right before the text, thinking
off: the template's empty <think> block). With --mmproj (an f16 file; needs llama.cpp's gguf-py on PYTHONPATH) the vision tower and merger run on
exactly that file's weights (the release is bf16; f16 rounds some small values).
--4x runs downsample_mode "4x" (no ViT merger, 4 patches per image token; the release's mmproj-model-f16-4x.gguf).
Writes the image embeddings (all views in output order), the top-10 logits of the last prompt row and the greedy continuation (ids and text).
"""
import json
import sys

import numpy as np
import torch
from PIL import Image
import transformers
from transformers import AutoConfig, AutoImageProcessor, AutoProcessor

model_dir, image_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
new_tokens = int(sys.argv[sys.argv.index("--new-tokens") + 1]) if "--new-tokens" in sys.argv else 64
# MiniCPMV4_6ForConditionalGeneration or MiniCPMV4_7ForConditionalGeneration (canvas M-RoPE positions, from the mm_token_type_ids the processor returns).
model = getattr(transformers, AutoConfig.from_pretrained(model_dir).architectures[0]).from_pretrained(model_dir, dtype=torch.float32).eval()
processor = AutoProcessor.from_pretrained(model_dir)
# The PIL image processor (MiniCPMV4_6ImageProcessorPil, also 4.7's), not the torchvision one AutoProcessor takes when torchvision is installed (its resize differs).
processor.image_processor = AutoImageProcessor.from_pretrained(model_dir, backend="pil")
if "--4x" in sys.argv:
    model.config.downsample_mode = model.model.config.downsample_mode = "4x"
    processor.image_processor.downsample_mode = "4x"
    processor.image_token_divisor = 4

if "--mmproj" in sys.argv:
    import gguf
    g = {t.name: torch.from_numpy(np.array(t.data).astype(np.float32).reshape([int(x) for x in reversed(t.shape)]))
         for t in gguf.GGUFReader(sys.argv[sys.argv.index("--mmproj") + 1]).tensors}
    vt, mg = model.model.vision_tower, model.model.merger.mlp[0]

    def put(param, name):
        with torch.no_grad():
            param.copy_(g[name].reshape(param.shape))

    put(vt.embeddings.patch_embedding.weight, "v.patch_embd.weight")
    put(vt.embeddings.patch_embedding.bias, "v.patch_embd.bias")
    put(vt.embeddings.position_embedding.weight, "v.position_embd.weight")
    for i, layer in enumerate(vt.encoder.layers):
        b = f"v.blk.{i}."
        for mod, name in ((layer.layer_norm1, "ln1"), (layer.layer_norm2, "ln2"), (layer.self_attn.q_proj, "attn_q"), (layer.self_attn.k_proj, "attn_k"),
                          (layer.self_attn.v_proj, "attn_v"), (layer.self_attn.out_proj, "attn_out"), (layer.mlp.fc1, "ffn_up"), (layer.mlp.fc2, "ffn_down")):
            put(mod.weight, b + name + ".weight")
            put(mod.bias, b + name + ".bias")
    m = vt.vit_merger
    for mod, name in ((m.layer_norm1, "ln1"), (m.self_attn.q_proj, "attn_q"), (m.self_attn.k_proj, "attn_k"), (m.self_attn.v_proj, "attn_v"),
                      (m.self_attn.out_proj, "attn_out"), (m.pre_norm, "ds_ln"), (m.linear_1, "ds_ffn_up"), (m.linear_2, "ds_ffn_down")):
        put(mod.weight, f"v.vit_merger.{name}.weight")
        put(mod.bias, f"v.vit_merger.{name}.bias")
    put(vt.post_layernorm.weight, "v.post_ln.weight")
    put(vt.post_layernorm.bias, "v.post_ln.bias")
    for mod, name in ((mg.pre_norm, "mm.input_norm"), (mg.linear_1, "mm.up"), (mg.linear_2, "mm.down")):
        put(mod.weight, name + ".weight")
        put(mod.bias, name + ".bias")

text = "<|im_start|>user\n<|image_pad|>Describe this image.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
inputs = processor(text=[text], images=[Image.open(image_path).convert("RGB")], return_tensors="pt")
with torch.no_grad():
    features = model.model.get_image_features(inputs["pixel_values"][:1], inputs["target_sizes"]).pooler_output
    embeddings = torch.cat(list(features))
    logits = model(**inputs).logits[0, -1]
    top = torch.topk(logits, 10)
    positions = None
    if hasattr(model.model, "get_rope_index"):
        # 4.7: the canvas positions [T, H, W] of every prompt row.
        positions = model.model.get_rope_index(inputs["input_ids"], inputs["mm_token_type_ids"], inputs["target_sizes"])[0][:, 0].tolist()
    generated = model.generate(**inputs, max_new_tokens=new_tokens, do_sample=False)[0, inputs["input_ids"].shape[1]:].tolist()

result = {
    "image_tokens": int(embeddings.shape[0]), "expanded_ids": inputs["input_ids"][0].tolist(),
    "embeddings": [round(v, 6) for v in embeddings.reshape(-1).tolist()],
    "top_ids": top.indices.tolist(), "top_logits": [round(v, 5) for v in top.values.tolist()], "greedy": generated,
    "text": processor.tokenizer.decode(generated),
}
if positions is not None:
    result["positions"] = positions
with open(out, "w") as f:
    json.dump(result, f)
print("tokens", result["image_tokens"], "top", list(zip(result["top_ids"], result["top_logits"]))[:5])
print(result["text"])
