"""Writes a tiny random Mistral 3 vision-language checkpoint (Mistral3ForConditionalGeneration: Ministral 3 text model, Pixtral tower with
the 2×2 patch merger) for the image tests (issue #87).

Usage: python mk_tiny_mistral3_vl.py <tokenizer_dir> <out_dir>

<tokenizer_dir> holds mistralai/Ministral-3-3B-Instruct-2512's tokenizer and processor files (tokenizer.json, tokenizer_config.json,
processor_config.json, chat_template.jinja); they are copied. Tower: 2 layers, width 32, 2 heads (head_dim 16), patch 8, gated SiLU MLP,
spatial merge 2; text: 2 Ministral 3 layers (YaRN rope with Llama-4 query scaling, as the real model), width 64.
Weights are drawn wider than the default init so the greedy continuation depends on the input. siglip_vl_reference.py writes the
references; the GGUF / mmproj files come from llama.cpp HEAD's convert_hf_to_gguf.py (--outtype f32, and --mmproj).
"""
import os
import shutil
import sys

import torch
from transformers import Mistral3Config, Mistral3ForConditionalGeneration

tokenizer_dir, out = sys.argv[1], sys.argv[2]
torch.manual_seed(71)
text = dict(model_type="ministral3", vocab_size=131072, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-5, max_position_embeddings=262144, tie_word_embeddings=True,
            rope_parameters={"rope_type": "yarn", "type": "yarn", "rope_theta": 1000000.0, "factor": 16.0, "beta_fast": 32.0, "beta_slow": 1.0,
                             "mscale": 1.0, "mscale_all_dim": 1.0, "original_max_position_embeddings": 16384, "llama_4_scaling_beta": 0.1})
vision = dict(model_type="pixtral", hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, head_dim=16,
              image_size=128, patch_size=8, hidden_act="silu", num_channels=3, rope_parameters={"rope_theta": 10000.0, "rope_type": "default"})
config = Mistral3Config(text_config=text, vision_config=vision, image_token_index=10, spatial_merge_size=2, projector_hidden_act="gelu",
                        multimodal_projector_bias=False, vision_feature_layer=-1, tie_word_embeddings=True)
config.architectures = ["Mistral3ForConditionalGeneration"]
model = Mistral3ForConditionalGeneration(config).eval()

with torch.no_grad():
    for name, p in model.named_parameters():
        if "norm" in name and name.endswith("weight"):
            p.copy_((torch.randn_like(p) * 0.1) + 1.0)
        elif name.endswith("bias"):
            p.normal_(0, 0.05)
        else:
            p.normal_(0, 0.08 if "vision" in name or "projector" in name else 0.2)

model.save_pretrained(out, safe_serialization=True)
for f in os.listdir(tokenizer_dir):
    if f.endswith((".json", ".jinja", ".txt")) and f not in ("config.json", "model.safetensors.index.json", "generation_config.json", "params.json"):
        shutil.copy(os.path.join(tokenizer_dir, f), os.path.join(out, f))
print("wrote", out)
