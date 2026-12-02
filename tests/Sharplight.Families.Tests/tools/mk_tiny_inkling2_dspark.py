#!/usr/bin/env python3
"""Tiny Inkling 2 DSpark drafter (#918) for the tiny looped Inkling 2 target at hidden size 192 (hf/tiny-random-inkling2-wide from
`mk_tiny_inkling2.py ~/models/hf 3 wide`: llama.cpp's DSpark graph needs a hidden size of at least 130).

Writes, under ~/models (MODELS_DIR):
  hf/tiny-random-inkling2-dspark/          the target's files + mtp_config in config.json + mtp.safetensors (vLLM's form:
                                           top-level fuse_weight, mask_embed, norm.weight, markov_head.*, layers.N.*)
  hf/tiny-random-inkling2-dspark-bundled/  the same drafter bundled at the top level of model.safetensors (turboderp's EXL3 sc_*
                                           layout, unquantized)
  gguf/tiny-random-inkling2-dspark-f32.gguf  llama.cpp's own conversion of the first folder (convert_hf_to_gguf.py --dspark)
  gguf/tiny-random-inkling2-wide-f32.gguf    the target's conversion (for llama.cpp's reference proposals, inkling2_dspark_reference.py)

Usage: mk_tiny_inkling2_dspark.py [llama.cpp checkout]   (default ~/src/llama.cpp-b12774; python with torch + safetensors,
e.g. the Mac mini's ~/venvs/diffusers; the conversion goes through convert_tiny_gguf.py).
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

MODELS = Path(os.environ.get("MODELS_DIR", Path.home() / "models"))
LLAMA = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "src" / "llama.cpp-b12774")
TARGET = MODELS / "hf" / "tiny-random-inkling2-wide"
OUT = MODELS / "hf" / "tiny-random-inkling2-dspark"
BUNDLED = MODELS / "hf" / "tiny-random-inkling2-dspark-bundled"
GGUF = MODELS / "gguf" / "tiny-random-inkling2-dspark-f32.gguf"

LAYERS, HEADS, KV_HEADS, HEAD_DIM, FFN, RANK, BLOCK, WINDOW = 3, 4, 2, 16, 128, 16, 4, 4
SEED = int(os.environ.get("DSPARK_SEED", "918"))

config = json.loads((TARGET / "config.json").read_text())
text = config["text_config"]
HIDDEN = text["hidden_size"]
loop = text["loop_config"]
visits = text["num_hidden_layers"] + (loop["num_passes"] - 1) * (loop["core_end"] - loop["core_start"])
mtp_config = {
    "hidden_size": HIDDEN,
    "num_hidden_layers": LAYERS,
    "num_attention_heads": HEADS,
    "num_key_value_heads": KV_HEADS,
    "head_dim": HEAD_DIM,
    "intermediate_size": FFN,
    "max_position_embeddings": 4096,
    "torch_dtype": "float32",
    "q_bias": False,
    "o_bias": False,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "local_layer_ids": [0, 2],
    "sliding_window_size": WINDOW,
    "block_size": BLOCK,
    "markov_rank": RANK,
    "markov_head_type": "rnn_hidden",
    # Layer-visit ids of the looped target (8 layers, core 2-5 run 3 times: 16 visits); the last is the final-norm output.
    "target_layer_ids": [1, 5, 11, visits],
}
taps = len(mtp_config["target_layer_ids"])
vocab = text["vocab_size"]

g = torch.Generator().manual_seed(SEED)


def rand(*shape, std=0.2):
    return (torch.randn(*shape, generator=g) * std).float()


def norm(n):
    return (1.0 + torch.randn(n, generator=g) * 0.1).float()


q_out, kv_out = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
drafter = {
    "fuse_weight": rand(LAYERS + 1, taps, std=1.0),
    "mask_embed": rand(HIDDEN, std=1.0),
    # Small output norm and head correction: logits well below the target's soft cap (10), so the drafts' top-2 gaps are not squeezed into ties.
    "norm.weight": 0.3 * norm(HIDDEN),
    "markov_head.dflare_norm.weight": norm(HIDDEN),
    "markov_head.markov_w1.weight": rand(vocab, RANK, std=0.5),
    "markov_head.rnn_proj.weight": rand(3 * RANK, 2 * RANK + 2 * HIDDEN, std=0.15),
    "markov_head.rnn_proj.bias": rand(3 * RANK, std=0.1),
    "markov_head.hidden_out.weight": rand(HIDDEN, RANK, std=0.08),
    "markov_head.hidden_out.bias": rand(HIDDEN, std=0.05),
}
for i in range(LAYERS):
    p = f"layers.{i}."
    drafter.update({
        p + "dflare_norm.weight": norm(HIDDEN),
        p + "input_layernorm.weight": norm(HIDDEN),
        p + "post_attention_layernorm.weight": norm(HIDDEN),
        p + "self_attn.q_proj.weight": rand(q_out, HIDDEN),
        p + "self_attn.k_proj.weight": rand(kv_out, HIDDEN),
        p + "self_attn.v_proj.weight": rand(kv_out, HIDDEN),
        p + "self_attn.o_proj.weight": rand(HIDDEN, q_out),
        p + "self_attn.q_norm.weight": norm(HEAD_DIM),
        p + "self_attn.k_norm.weight": norm(HEAD_DIM),
        p + "self_attn.k_proj_ctx.weight": rand(kv_out, HIDDEN),
        p + "self_attn.v_proj_ctx.weight": rand(kv_out, HIDDEN),
        p + "self_attn.k_norm_ctx.weight": norm(HEAD_DIM),
        p + "mlp.gate_proj.weight": rand(FFN, HIDDEN),
        p + "mlp.up_proj.weight": rand(FFN, HIDDEN),
        p + "mlp.down_proj.weight": rand(HIDDEN, FFN),
    })

for folder in (OUT, BUNDLED):
    if folder.exists():
        shutil.rmtree(folder)
    shutil.copytree(TARGET, folder, ignore=shutil.ignore_patterns("reference_*"))
    config["mtp_config"] = mtp_config
    (folder / "config.json").write_text(json.dumps(config, indent=2))

save_file(drafter, str(OUT / "mtp.safetensors"))
bundled = load_file(str(TARGET / "model.safetensors"))
bundled.update(drafter)
save_file(bundled, str(BUNDLED / "model.safetensors"))

GGUF.parent.mkdir(parents=True, exist_ok=True)
# convert_tiny_gguf.py relaxes the converter's tokenizer check for the tiny GPT-2 tokenizer.
env = dict(os.environ, TINY_CONVERT_ARGS="--dspark")
subprocess.run([sys.executable, str(Path(__file__).with_name("convert_tiny_gguf.py")), str(LLAMA), str(OUT), str(GGUF)], check=True, env=env)
TARGET_GGUF = MODELS / "gguf" / "tiny-random-inkling2-wide-f32.gguf"
subprocess.run([sys.executable, str(Path(__file__).with_name("convert_tiny_gguf.py")), str(LLAMA), str(TARGET), str(TARGET_GGUF)], check=True)
print("wrote", OUT, BUNDLED, GGUF, TARGET_GGUF)
