"""Tiny copy of speculators' DSpark drafter for Mistral Small 4 (shanjiaz/dspark-mistral-small-119b, #878).

The released config.json at tiny sizes: `DSparkDraftModel`, a `transformer_layer_config` with a qwen3 backbone of 5 sliding layers
(window 2048), YaRN `rope_parameters` (factor 128, original 8192, beta 32 / 1), the full vocabulary (`draft_vocab_size` = `vocab_size`, so
no d2t and llama.cpp drops the drafter's lm_head), the confidence head, its own `embed_tokens` and `aux_hidden_state_layer_ids` [2, 18, 33].
Tensor names are those of the release's safetensors header. Random bf16 weights; converted to an f32 GGUF with llama.cpp's
convert_hf_to_gguf.py (`DSparkModel`) so `MistralDsparkDrafterImportTests.SpeculatorsYarnDrafter_MatchesItsGguf` can compare both imports.

The vocabulary is the tokenizer's (Qwen3's 151936 from TOKENIZER_DIR: the converter takes the target's tokenizer and pads to vocab_size).

Usage: mk_tiny_dspark_speculators_yarn.py [OUT_HF_DIR] [OUT_GGUF] [LLAMA_CPP_DIR] [TOKENIZER_DIR]
Defaults: ~/models/hf/tiny-random-dspark-speculators-yarn, ~/models/gguf/tiny-random-dspark-speculators-yarn-f32.gguf,
~/scratch/llama.cpp-head, ~/models/hf/tiny-random-qwen3-dspark-target. Needs numpy, torch and safetensors.
"""

import json
import os
import subprocess
import sys

import numpy as np
import torch
from safetensors.torch import save_file

HOME = os.path.expanduser("~")


def arg(i):
    """Command-line argument i; missing or empty = the default."""
    return sys.argv[i] if len(sys.argv) > i and sys.argv[i] else None


OUT = arg(1) or os.path.join(HOME, "models/hf/tiny-random-dspark-speculators-yarn")
GGUF = arg(2) or os.path.join(HOME, "models/gguf/tiny-random-dspark-speculators-yarn-f32.gguf")
LLAMA = arg(3) or os.path.join(HOME, "scratch/llama.cpp-head")
TOKENIZER = arg(4) or os.path.join(HOME, "models/hf/tiny-random-qwen3-dspark-target")

HIDDEN, HEADS, KV_HEADS, HEAD_DIM, FFN, LAYERS, RANK, VOCAB = 32, 4, 4, 8, 48, 5, 4, 151936
AUX = [2, 18, 33]

config = {
    "architectures": ["DSparkDraftModel"],
    "auto_map": {"": "config.DSparkSpeculatorConfig"},
    "aux_hidden_state_layer_ids": AUX,
    "block_size": 8,
    "ce_loss_alpha": 0.1,
    "confidence_head_alpha": 1.0,
    "confidence_head_with_markov": True,
    "draft_vocab_size": VOCAB,
    "dtype": "bfloat16",
    "enable_confidence_head": True,
    "l1_loss_alpha": 0.9,
    "markov_head_type": "vanilla",
    "markov_rank": RANK,
    "mask_token_id": 11,
    "max_anchors": 3072,
    "sliding_window_non_causal": False,
    "speculators_config": {
        "algorithm": "dspark",
        "default_proposal_method": "greedy",
        "proposal_methods": [{"accept_tolerance": 0.0, "proposal_type": "greedy", "speculative_tokens": 7, "verifier_accept_k": 1}],
        "verifier": {"architectures": ["Mistral3ForConditionalGeneration"], "name_or_path": "mistralai/Mistral-Small-4-119B-2603"},
    },
    "speculators_model_type": "dspark",
    "speculators_version": "0.5.0.dev126",
    "target_hidden_size": None,
    "tie_word_embeddings": False,
    "transformer_layer_config": {
        "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": None, "eos_token_id": None, "head_dim": HEAD_DIM,
        "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": FFN,
        "layer_types": ["sliding_attention"] * LAYERS, "max_position_embeddings": 1048576, "max_window_layers": 28, "model_type": "qwen3",
        "num_attention_heads": HEADS, "num_hidden_layers": LAYERS, "num_key_value_heads": KV_HEADS, "pad_token_id": None,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {"beta_fast": 32.0, "beta_slow": 1.0, "factor": 128.0, "original_max_position_embeddings": 8192,
                            "rope_theta": 10000.0, "rope_type": "yarn"},
        "sliding_window": 2048, "tie_word_embeddings": False, "use_cache": True, "use_sliding_window": True, "vocab_size": VOCAB,
    },
    "transformers_version": "5.6.0",
}

rng = np.random.default_rng(878)


def w(*shape, std=0.1):
    return torch.from_numpy(rng.normal(0, std, shape).astype(np.float32)).to(torch.bfloat16)


tensors = {
    "confidence_head.proj.bias": w(1),
    "confidence_head.proj.weight": w(1, HIDDEN + RANK),
    "embed_tokens.weight": w(VOCAB, HIDDEN),
    "fc.weight": w(HIDDEN, len(AUX) * HIDDEN),
    "hidden_norm.weight": 1 + w(HIDDEN),
    "lm_head.weight": w(VOCAB, HIDDEN),
    "markov_head.markov_w1.weight": w(VOCAB, RANK),
    "markov_head.markov_w2.weight": w(VOCAB, RANK),
    "norm.weight": 1 + w(HIDDEN),
}
for i in range(LAYERS):
    p = f"layers.{i}."
    tensors |= {
        p + "input_layernorm.weight": 1 + w(HIDDEN),
        p + "post_attention_layernorm.weight": 1 + w(HIDDEN),
        p + "self_attn.q_proj.weight": w(HEADS * HEAD_DIM, HIDDEN),
        p + "self_attn.k_proj.weight": w(KV_HEADS * HEAD_DIM, HIDDEN),
        p + "self_attn.v_proj.weight": w(KV_HEADS * HEAD_DIM, HIDDEN),
        p + "self_attn.o_proj.weight": w(HIDDEN, HEADS * HEAD_DIM),
        p + "self_attn.q_norm.weight": 1 + w(HEAD_DIM),
        p + "self_attn.k_norm.weight": 1 + w(HEAD_DIM),
        p + "mlp.gate_proj.weight": w(FFN, HIDDEN),
        p + "mlp.up_proj.weight": w(FFN, HIDDEN),
        p + "mlp.down_proj.weight": w(HIDDEN, FFN),
    }

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "config.json"), "w") as f:
    json.dump(config, f, indent=2)
save_file(tensors, os.path.join(OUT, "model.safetensors"), metadata={"format": "pt"})

os.makedirs(os.path.dirname(GGUF), exist_ok=True)
subprocess.run([sys.executable, os.path.join(LLAMA, "convert_hf_to_gguf.py"), OUT, "--outtype", "f32", "--outfile", GGUF,
                "--target-model-dir", TOKENIZER], check=True, env={**os.environ, "PYTHONPATH": os.path.join(LLAMA, "gguf-py")})
print("wrote", OUT, GGUF)
