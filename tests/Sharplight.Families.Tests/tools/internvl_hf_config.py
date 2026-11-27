"""Writes an InternVL -hf config dir (config.json, tokenizer and processor files) for a release without an -hf repo (InternVL 2.5), so that
internvl_reference.py can build the model from its config and take every weight from the GGUF files (--gguf --mmproj).

Usage: python internvl_hf_config.py <template -hf dir> <text.gguf> <mmproj.gguf> <out dir>   (needs llama.cpp's gguf-py on PYTHONPATH)

The template supplies the tokenizer, processor files and the config's layout (InternVL3-*-hf with the Qwen2.5 tokenizer for InternVL 2.5's
Qwen2.5 text models: same vocabulary and <img> / </img> / <IMG_CONTEXT> ids); the text model's sizes come from the GGUF (qwen2 / qwen3 keys),
the tower's from the mmproj (clip.vision.*), and the output matrix is untied when the GGUF has output.weight. An InternLM2 text GGUF
(InternVL2_5-2B / 26B; transformers' InternVL has no InternLM2 text model) becomes a Qwen2 config of the same sizes: only good for
internvl_reference.py --vision-only, where the text model is a one-layer stand-in and only its hidden size (the projector's output) counts.
"""
import json
import os
import shutil
import sys

import gguf

template, text_path, mmproj_path, out = sys.argv[1:5]


def fields(path):
    r = gguf.GGUFReader(path)
    return {k: f.contents() for k, f in r.fields.items() if not k.startswith("tokenizer.")}, {t.name for t in r.tensors}


text, text_tensors = fields(text_path)
vision, vision_tensors = fields(mmproj_path)
arch = text["general.architecture"]
config = json.load(open(os.path.join(template, "config.json")))
# float32 metadata (1e-6 reads back as 9.99999997e-07) is rounded to the value the converter wrote.
t = config["text_config"]
t.pop("rope_scaling", None)
t.update(model_type="qwen2" if arch == "internlm2" else arch,
         architectures=[{"qwen2": "Qwen2ForCausalLM", "qwen3": "Qwen3ForCausalLM", "internlm2": "Qwen2ForCausalLM"}[arch]],
         hidden_size=text[f"{arch}.embedding_length"], num_hidden_layers=text[f"{arch}.block_count"],
         intermediate_size=text[f"{arch}.feed_forward_length"], num_attention_heads=text[f"{arch}.attention.head_count"],
         num_key_value_heads=text[f"{arch}.attention.head_count_kv"], rope_theta=float(f'{text[f"{arch}.rope.freq_base"]:.6g}'),
         max_window_layers=text[f"{arch}.block_count"], tie_word_embeddings="output.weight" not in text_tensors)
config["tie_word_embeddings"] = t["tie_word_embeddings"]
v = config["vision_config"]
rms = "v.blk.0.ln1.bias" not in vision_tensors
v.update(hidden_size=vision["clip.vision.embedding_length"], num_hidden_layers=vision["clip.vision.block_count"],
         intermediate_size=vision["clip.vision.feed_forward_length"], num_attention_heads=vision["clip.vision.attention.head_count"],
         layer_norm_eps=float(f'{vision["clip.vision.attention.layer_norm_epsilon"]:.6g}'), norm_type="rms_norm" if rms else "layer_norm",
         attention_bias="v.blk.0.attn_q.bias" in vision_tensors, use_qk_norm="v.blk.0.attn_q_norm.weight" in vision_tensors)
os.makedirs(out, exist_ok=True)
for name in os.listdir(template):
    if name != "config.json" and not name.endswith(".safetensors") and not name.endswith(".safetensors.index.json"):
        shutil.copy(os.path.join(template, name), out)
with open(os.path.join(out, "config.json"), "w") as f:
    json.dump(config, f, indent=2)
print(arch, t["hidden_size"], t["num_hidden_layers"], "layers; tower", v["hidden_size"], v["num_hidden_layers"], "layers,", v["norm_type"])
