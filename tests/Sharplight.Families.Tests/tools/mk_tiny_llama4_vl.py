"""Writes a tiny random Llama 4 vision-language checkpoint (Llama4ForConditionalGeneration: Llama 4 MoE text model, the Llama 4 vision tower
with class token, 2-D rope, pixel shuffle and the MLP adapter) for the image tests (issue #130).

Usage: python mk_tiny_llama4_vl.py <tokenizer_dir> <out_dir>

<tokenizer_dir> holds a Llama 4 tokenizer (tokenizer.json, tokenizer_config.json, special_tokens_map.json, chat_template.json and the processor
files; the Hub's tiny-random/llama-4 has them, ungated); they are copied. Tower: 2 layers, width 32, 2 heads (head_dim 16), patch 14, tiles of
56 pixels (a 4×4 patch grid, 4 tokens per tile after the pixel shuffle), adapter width 64; text: 4 Llama 4 layers (every fourth a NoPE layer,
MoE every second with 4 experts and a shared expert), width 64. Weights are drawn wider than the default init so the greedy continuation
depends on the input. siglip_vl_reference.py writes the references; the GGUF / mmproj files come from llama.cpp HEAD's convert_hf_to_gguf.py
(--outtype f32) and convert_tiny_mmproj.py.
"""
import json
import os
import shutil
import sys

import torch
from transformers import Llama4Config, Llama4ForConditionalGeneration

tokenizer_dir, out = sys.argv[1], sys.argv[2]
torch.manual_seed(130)
text = dict(vocab_size=202048, hidden_size=64, intermediate_size=64, intermediate_size_mlp=128, num_hidden_layers=4, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-5, rope_theta=500000.0, num_local_experts=4, num_experts_per_tok=1,
            interleave_moe_layer_step=2, attention_chunk_size=8192, use_qk_norm=True, attn_temperature_tuning=True, floor_scale=8192,
            attn_scale=0.1, bos_token_id=200000, eos_token_id=[200001, 200007, 200008], pad_token_id=200018, tie_word_embeddings=False)
vision = dict(hidden_size=32, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2, image_size=56, patch_size=14, num_channels=3,
              hidden_act="gelu", norm_eps=1e-5, pixel_shuffle_ratio=0.5, projector_input_dim=64, projector_output_dim=64, vision_output_dim=64,
              rope_theta=10000, vision_feature_layer=-1, vision_feature_select_strategy="default", multi_modal_projector_bias=False)
config = Llama4Config(text_config=text, vision_config=vision, boi_token_index=200080, eoi_token_index=200081, image_token_index=200092,
                      tie_word_embeddings=False)
config.architectures = ["Llama4ForConditionalGeneration"]
model = Llama4ForConditionalGeneration(config).eval()

with torch.no_grad():
    for name, p in model.named_parameters():
        if ("norm" in name or "layernorm" in name) and name.endswith("weight"):
            p.copy_((torch.randn_like(p) * 0.1) + 1.0)
        elif name.endswith("bias") or "norm" in name:
            p.normal_(0, 0.05)
        elif "embedding" in name and "vision" in name:
            p.normal_(0, 0.5)
        else:
            p.normal_(0, 0.08 if "vision" in name or "projector" in name else 0.2)

model.save_pretrained(out, safe_serialization=True)
for f in os.listdir(tokenizer_dir):
    if f.endswith((".json", ".jinja", ".txt")) and f not in ("config.json", "model.safetensors.index.json", "generation_config.json"):
        shutil.copy(os.path.join(tokenizer_dir, f), os.path.join(out, f))
# The processor's tile size is the tower's image size.
pre = os.path.join(out, "preprocessor_config.json")
if os.path.exists(pre):
    with open(pre) as f:
        cfg = json.load(f)
    cfg["size"] = {"height": vision["image_size"], "width": vision["image_size"]}
    with open(pre, "w") as f:
        json.dump(cfg, f, indent=2)
print("wrote", out)
