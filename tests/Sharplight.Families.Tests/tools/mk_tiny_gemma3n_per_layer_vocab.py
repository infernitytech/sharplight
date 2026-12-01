"""Writes the fixture of Gemma3nPerLayerVocabTests: a very small random Gemma 3n language model whose per-layer embedding table has fewer rows
(48) than the vocabulary (64), with transformers' logits for a prompt that uses ids of both ranges.

Usage: python mk_tiny_gemma3n_per_layer_vocab.py <out_dir>   (transformers 5: Gemma3nTextModel maps ids past the per-layer table to row 0)

Writes config.json, model.safetensors, reference.json ({"prompt_ids", "logits" [T][V]}) and a placeholder BPE tokenizer.json (the importer needs one).
"""
import json
import os
import sys

import torch
from transformers import Gemma3nForCausalLM, Gemma3nTextConfig

out = sys.argv[1]
torch.manual_seed(29)
config = Gemma3nTextConfig(vocab_size=64, vocab_size_per_layer_input=48, hidden_size=32, hidden_size_per_layer_input=8,
                           intermediate_size=[48] * 4, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
                           head_dim=16, laurel_rank=8, altup_num_inputs=4, num_kv_shared_layers=2, sliding_window=8,
                           layer_types=["sliding_attention", "full_attention"] * 2, activation_sparsity_pattern=[0.95, 0.0, 0.0, 0.0],
                           max_position_embeddings=256, final_logit_softcapping=30.0, rms_norm_eps=1e-6)
config.architectures = ["Gemma3nForCausalLM"]
model = Gemma3nForCausalLM(config).eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        if "norm" in name and p.dim() == 1:
            p.copy_(1.0 + 0.2 * torch.randn_like(p))
        elif "correct_output_scale" in name:
            p.normal_(0.0, 0.3)
        elif p.dim() >= 2:
            p.normal_(0.0, 0.5 if "embed_tokens" in name else 1.5 / p.shape[-1] ** 0.5)
        else:
            p.normal_(0.0, 0.1)
    model.model.embed_tokens_per_layer.weight[0].normal_(0.0, 0.5)   # the fallback row must not be the padding row's zeros
    prompt = [2, 47, 48, 10, 60, 63, 5, 49, 0, 31, 55, 1]
    logits = model(torch.tensor([prompt])).logits[0]
model.save_pretrained(out, safe_serialization=True)
if os.path.exists(os.path.join(out, "generation_config.json")):
    os.remove(os.path.join(out, "generation_config.json"))
with open(os.path.join(out, "reference.json"), "w") as f:
    json.dump({"prompt_ids": prompt, "logits": [[round(v, 5) for v in row] for row in logits.tolist()]}, f)
with open(os.path.join(out, "tokenizer.json"), "w") as f:
    json.dump({"version": "1.0", "added_tokens": [], "normalizer": None, "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
               "post_processor": None, "decoder": {"type": "ByteLevel"},
               "model": {"type": "BPE", "vocab": {chr(0x30 + i): i for i in range(64)}, "merges": []}}, f)
print("wrote", out, "argmax", logits.argmax(-1).tolist())
