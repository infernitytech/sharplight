"""transformers reference for InternVL (InternVLForConditionalGeneration, float32) on an image file, with the prompt of the GGUF's chat template.

Usage: python internvl_reference.py <InternVL-hf dir> <image.png> <out.json> [--new-tokens N] [--gguf <text.gguf>] [--mmproj <mmproj.gguf>] [--vision-only]

With --gguf / --mmproj (f16 / bf16 files; needs llama.cpp's gguf-py on PYTHONPATH) the model runs on exactly those files' weights: ggml-org's GGUFs come
from OpenGVLab's checkpoint, whose weights differ from the -hf release's in the f16 rounding, and the tower turns that into ~10 % relative rms in the
image embeddings (the class row is an attention sink of magnitude ~200). When the -hf dir has no safetensors (config and tokenizer only) the model is
built from its config and every weight must come from the files. --vision-only (with --mmproj) runs the tower and projector only, on a one-layer text
model, and writes just the embeddings: the 6B-ViT releases' text models do not fit in float32. The tower may be InternViT-300M (LayerNorm) or
InternViT-6B (RMS norms without biases, full-width query / key RMS norms); the text model Qwen2 or Qwen3.

The image goes through the model's dynamic tiling with Pillow (GotOcr2ImageProcessorPil with crop_to_patches, 1..12 tiles of 448 pixels, then the
thumbnail; the -hf release's preprocessor_config.json leaves crop_to_patches off, OpenGVLab's own pipeline and llama.cpp tile). The prompt is what
the GGUF's template renders for "<IMG_CONTEXT>Describe this image." (the image marker right before the text, where llama-mtmd-cli puts it; without
--gguf the Qwen2 template with its default system prompt), the image expanded to <img>, one <IMG_CONTEXT> per image row and </img>.
Writes the image embeddings (all views in output order), the top-10 logits of the last prompt row and the greedy continuation (ids and text).
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from transformers import AutoConfig, AutoImageProcessor, AutoTokenizer, InternVLForConditionalGeneration

model_dir, image_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
new_tokens = int(sys.argv[sys.argv.index("--new-tokens") + 1]) if "--new-tokens" in sys.argv else 64
vision_only = "--vision-only" in sys.argv
tokenizer = AutoTokenizer.from_pretrained(model_dir)
processor = AutoImageProcessor.from_pretrained(model_dir, backend="pil")
if vision_only or not any(f.endswith(".safetensors") for f in os.listdir(model_dir)):
    config = AutoConfig.from_pretrained(model_dir)
    if vision_only:
        config.text_config.num_hidden_layers = 1
        config.text_config.vocab_size = 16
    config.vision_config.initializer_range = 0.0
    model = InternVLForConditionalGeneration(config).float().eval()
else:
    model = InternVLForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32).eval()


def load_gguf(path):
    # Tensors stay in the memory-mapped file until put() converts one (a 6B tower is 24 GB in float32).
    import gguf
    return {t.name: t for t in gguf.GGUFReader(path).tensors}


def bf16_to_f32(raw):
    return (np.asarray(raw).view(np.uint16).astype(np.uint32) << 16).view(np.float32)


def put(param, tensors, name):
    import gguf
    t = tensors[name]
    data = bf16_to_f32(t.data) if t.tensor_type == gguf.GGMLQuantizationType.BF16 else np.asarray(t.data).astype(np.float32)
    with torch.no_grad():
        param.copy_(torch.from_numpy(data.reshape(-1)).reshape(param.shape))


def put_optional(module, tensors, name):
    # Weight and, when the module has one, bias (InternViT-6B and Qwen3 have no biases).
    put(module.weight, tensors, name + ".weight")
    if getattr(module, "bias", None) is not None:
        put(module.bias, tensors, name + ".bias")


if "--mmproj" in sys.argv:
    g = load_gguf(sys.argv[sys.argv.index("--mmproj") + 1])
    vt, pj = model.model.vision_tower, model.model.multi_modal_projector
    put(vt.embeddings.cls_token, g, "v.class_embd")
    put_optional(vt.embeddings.patch_embeddings.projection, g, "v.patch_embd")
    put(vt.embeddings.position_embeddings, g, "v.position_embd.weight")
    for i, layer in enumerate(vt.encoder.layer):
        b = f"v.blk.{i}."
        for module, n in [(layer.attention.q_proj, "attn_q"), (layer.attention.k_proj, "attn_k"), (layer.attention.v_proj, "attn_v"),
                          (layer.attention.projection_layer, "attn_out"), (layer.mlp.fc1, "ffn_up"), (layer.mlp.fc2, "ffn_down"),
                          (layer.layernorm_before, "ln1"), (layer.layernorm_after, "ln2")]:
            put_optional(module, g, b + n)
        if hasattr(layer.attention.q_norm, "weight"):
            put(layer.attention.q_norm.weight, g, b + "attn_q_norm.weight")
            put(layer.attention.k_norm.weight, g, b + "attn_k_norm.weight")
        put(layer.lambda_1, g, b + "ls1.weight")
        put(layer.lambda_2, g, b + "ls2.weight")
    for module, n in [(pj.layer_norm, "0"), (pj.linear_1, "1"), (pj.linear_2, "3")]:
        put_optional(module, g, f"mm.model.mlp.{n}")
if "--gguf" in sys.argv and not vision_only:
    g = load_gguf(sys.argv[sys.argv.index("--gguf") + 1])
    lm = model.model.language_model
    put(lm.embed_tokens.weight, g, "token_embd.weight")
    put(lm.norm.weight, g, "output_norm.weight")
    if "output.weight" in g:
        # A separate output matrix: untie it first (configs without tie_word_embeddings tie by default, and copying output.weight into the
        # shared parameter would overwrite the input embeddings).
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
    put(model.lm_head.weight, g, "output.weight" if "output.weight" in g else "token_embd.weight")
    for i, layer in enumerate(lm.layers):
        b = f"blk.{i}."
        a = layer.self_attn
        for module, n in [(a.q_proj, "attn_q"), (a.k_proj, "attn_k"), (a.v_proj, "attn_v")]:
            put_optional(module, g, b + n)
        if hasattr(a, "q_norm"):
            put(a.q_norm.weight, g, b + "attn_q_norm.weight")
            put(a.k_norm.weight, g, b + "attn_k_norm.weight")
        put(a.o_proj.weight, g, b + "attn_output.weight")
        put(layer.mlp.gate_proj.weight, g, b + "ffn_gate.weight")
        put(layer.mlp.up_proj.weight, g, b + "ffn_up.weight")
        put(layer.mlp.down_proj.weight, g, b + "ffn_down.weight")
        put(layer.input_layernorm.weight, g, b + "attn_norm.weight")
        put(layer.post_attention_layernorm.weight, g, b + "ffn_norm.weight")

image = Image.open(image_path).convert("RGB")
pixel_values = torch.from_numpy(np.asarray(processor(images=[image], crop_to_patches=True, return_tensors="np")["pixel_values"], dtype=np.float32))
config = model.config
with torch.no_grad():
    embeddings = model.model.get_image_features(pixel_values, vision_feature_layer=config.vision_feature_layer,
                                                vision_feature_select_strategy=config.vision_feature_select_strategy).pooler_output
    embeddings = embeddings.reshape(-1, config.text_config.hidden_size)
    if vision_only:
        with open(out, "w") as f:
            json.dump({"views": int(pixel_values.shape[0]), "image_tokens": int(embeddings.shape[0]),
                       "embeddings": [round(v, 6) for v in embeddings.reshape(-1).tolist()]}, f)
        print(int(pixel_values.shape[0]), "views", int(embeddings.shape[0]), "tokens")
        sys.exit(0)
    if "--gguf" in sys.argv:
        import gguf
        import jinja2
        field = gguf.GGUFReader(sys.argv[sys.argv.index("--gguf") + 1]).fields["tokenizer.chat_template"]
        template = jinja2.Environment(loader=jinja2.BaseLoader()).from_string(bytes(field.parts[field.data[0]]).decode())
        text = template.render(messages=[{"role": "user", "content": "<IMG_CONTEXT>Describe this image."}], add_generation_prompt=True)
    else:
        text = ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
                "<|im_start|>user\n<IMG_CONTEXT>Describe this image.<|im_end|>\n<|im_start|>assistant\n")
    expanded = text.replace("<IMG_CONTEXT>", "<img>" + "<IMG_CONTEXT>" * int(embeddings.shape[0]) + "</img>")
    input_ids = torch.tensor([tokenizer(expanded, add_special_tokens=False).input_ids])
    logits = model(input_ids=input_ids, pixel_values=pixel_values).logits[0, -1]
    top = torch.topk(logits, 10)
    generated = model.generate(input_ids=input_ids, pixel_values=pixel_values, max_new_tokens=new_tokens, do_sample=False)[0, input_ids.shape[1]:].tolist()

result = {
    "views": int(pixel_values.shape[0]), "image_tokens": int(embeddings.shape[0]),
    "embeddings": [round(v, 6) for v in embeddings.reshape(-1).tolist()],
    "top_ids": top.indices.tolist(), "top_logits": [round(v, 5) for v in top.values.tolist()],
    "greedy": generated, "text": tokenizer.decode(generated, skip_special_tokens=True),
}
with open(out, "w") as f:
    json.dump(result, f)
print(result["views"], "views", result["image_tokens"], "tokens; top", list(zip(result["top_ids"], result["top_logits"]))[:3])
print(result["text"])
