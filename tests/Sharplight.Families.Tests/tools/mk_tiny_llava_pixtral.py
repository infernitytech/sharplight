"""Writes a tiny random LLaVA + Pixtral checkpoint (LlavaForConditionalGeneration with a pixtral vision_config and a Mistral text model, the
layout of mistral-community/pixtral-12b: no patch merger, the projector linear_1 → GELU → linear_2 with biases, no projector norm) for the image
tests (issue #206).

Usage: python mk_tiny_llava_pixtral.py <tokenizer_dir> <out_dir>

<tokenizer_dir> holds mistral-community/pixtral-12b's tokenizer and processor files (tokenizer.json, tokenizer_config.json, special_tokens_map.json,
processor_config.json, preprocessor_config.json, chat_template.json); they are copied. Tower: 2 layers, width 32, 2 heads (head_dim 16), patch 8,
gated SiLU MLP; text: 2 Mistral layers, width 64. Like the real config.json, vision_config leaves the PixtralVisionConfig defaults it shares
(num_channels) out and text_config omits hidden_act / tie_word_embeddings. Weights are drawn wider than the default init so the greedy
continuation depends on the input. siglip_vl_reference.py writes the references.
"""
import json
import os
import shutil
import sys

import torch
from transformers import LlavaConfig, LlavaForConditionalGeneration

tokenizer_dir, out = sys.argv[1], sys.argv[2]
torch.manual_seed(206)
text = dict(model_type="mistral", vocab_size=131072, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-5, max_position_embeddings=4096, rope_theta=1000000000.0, sliding_window=None,
            tie_word_embeddings=False)
vision = dict(model_type="pixtral", hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, head_dim=16,
              image_size=128, patch_size=8, hidden_act="silu", rope_theta=10000.0)
config = LlavaConfig(text_config=text, vision_config=vision, image_token_index=10, projector_hidden_act="gelu", multimodal_projector_bias=True,
                     vision_feature_layer=-1, vision_feature_select_strategy="full", image_seq_length=1, tie_word_embeddings=False)
config.architectures = ["LlavaForConditionalGeneration"]
model = LlavaForConditionalGeneration(config).eval()

with torch.no_grad():
    for name, p in model.named_parameters():
        if "norm" in name and name.endswith("weight"):
            p.copy_((torch.randn_like(p) * 0.1) + 1.0)
        elif name.endswith("bias"):
            p.normal_(0, 0.05)
        else:
            p.normal_(0, 0.08 if "vision" in name or "projector" in name else 0.2)

model.save_pretrained(out, safe_serialization=True)
# Strip the keys the real pixtral-12b config.json leaves at their class defaults, so the importer's defaults are exercised.
path = os.path.join(out, "config.json")
with open(path) as f:
    saved = json.load(f)
saved["vision_config"].pop("num_channels", None)
for k in ("hidden_act", "tie_word_embeddings"):
    saved["text_config"].pop(k, None)
with open(path, "w") as f:
    json.dump(saved, f, indent=2)
for f in os.listdir(tokenizer_dir):
    if f.endswith((".json", ".jinja", ".txt")) and f not in ("config.json", "model.safetensors.index.json", "generation_config.json", "params.json"):
        shutil.copy(os.path.join(tokenizer_dir, f), os.path.join(out, f))
print("wrote", out)
