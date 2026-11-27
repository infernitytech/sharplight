"""Turns mlx-community's PaliGemma (2) bf16 checkpoint back into a transformers checkpoint: the patch convolution [O, H, W, C] -> [O, C, H, W],
the config rebuilt from its text / vision parts, then loaded and saved by transformers (bf16). Usage: convert_mlx_paligemma.py <mlx dir> <out dir>"""
import json, os, shutil, sys, tempfile
import torch
from safetensors.torch import load_file, save_file
from transformers import PaliGemmaConfig, PaliGemmaForConditionalGeneration

src, out = sys.argv[1:3]
cfg = json.load(open(f"{src}/config.json"))
tensors = {}
for f in sorted(set(json.load(open(f"{src}/model.safetensors.index.json"))["weight_map"].values())):
    tensors.update(load_file(f"{src}/{f}"))
w = tensors["vision_tower.vision_model.embeddings.patch_embedding.weight"]
tensors["vision_tower.vision_model.embeddings.patch_embedding.weight"] = w.permute(0, 3, 1, 2).contiguous()
keep_text = ["vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
             "hidden_activation", "max_position_embeddings", "rms_norm_eps", "rope_theta", "attention_bias", "query_pre_attn_scalar",
             "sliding_window", "final_logit_softcapping", "attn_logit_softcapping", "model_type", "bos_token_id", "eos_token_id", "pad_token_id"]
keep_vision = ["hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_channels", "patch_size", "image_size",
               "layer_norm_eps", "hidden_act", "projection_dim", "model_type", "vision_use_head"]
text = {k: cfg["text_config"][k] for k in keep_text if k in cfg["text_config"]}
vision = {k: cfg["vision_config"][k] for k in keep_vision if k in cfg["vision_config"]}
config = PaliGemmaConfig(text_config=text, vision_config=vision, image_token_index=cfg["image_token_index"], projection_dim=cfg["projection_dim"],
                         hidden_size=cfg["hidden_size"], bos_token_id=2, eos_token_id=1, pad_token_id=0)
with tempfile.TemporaryDirectory() as tmp:
    config.save_pretrained(tmp)
    save_file(tensors, f"{tmp}/model.safetensors", metadata={"format": "pt"})
    model = PaliGemmaForConditionalGeneration.from_pretrained(tmp, dtype=torch.bfloat16)
model.save_pretrained(out)
for f in ["preprocessor_config.json", "special_tokens_map.json", "tokenizer_config.json", "tokenizer.json"]:
    shutil.copy(f"{src}/{f}", f"{out}/{f}")
print(model.config)
