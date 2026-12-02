#!/usr/bin/env python3
"""Writes the tiny DeepSeek-V4 / V4.1 DSpark drafters of `DSPARK_VARIANT=dsv4|dsv41 mk_tiny_dspark.py` (#813, #888) in deepseek-ai's own form
(#890): the drafter bundled into a DeepSeek checkpoint as its multi-token-prediction stages `mtp.0..2.*` (DeepSeek-V4-Flash-DSpark /
DeepSeek-V4-Pro-DSpark: config `deepseek_v4` with `dspark_*` keys; DeepSeek-V4.1-Flash-1017: `deepseek_v41`, keys in `text_config`), the
inverse of llama.cpp's conversion/deepseek.py DeepseekV4DSparkModel / conversion/deepseek41.py DeepseekV41DSparkModel.

Each folder gets config.json and model.safetensors with the drafter's tensors in f32 (the GGUF's values, so the HF importer's canonical weights
equal the GGUF's bit for bit) plus two stand-ins for the target's tensors (`norm.weight`, `layers.0.attn_norm.weight`) that the drafter must
skip; V4.1 also gets the image routing bias `ffn.gate.bias_vl` (zeros) that llama.cpp drops. The drafter opens as `<folder>/mtp.safetensors`
(no such file: the path names the bundled drafter); its reference is the GGUF's `.reference.json`.

V4: target layer ids are layer outputs (GGUF target_layers - 1), as many stages as the shards hold (num_nextn_predict_layers 1, as released),
Markov head `markov_head.markov_w1` / `markov_w2`, `hc_head_*` in the last stage. V4.1: `num_nextn_predict_layers` 3, ids as they are,
`dspark_n_routed_experts` / `dspark_num_experts_per_tok` (the trunk's `n_routed_experts` differs), `markov_head.embed` / `head`.

Usage: mk_tiny_dspark_dsv4_hf.py [GGUF_DIR] [OUT_HF_DIR] [LLAMA_CPP_DIR]   (defaults ~/models/gguf, ~/models/hf, ~/src/llama.cpp-b12774)
Needs numpy and the llama.cpp checkout's gguf-py.
"""
import json
import os
import struct
import sys

import numpy as np

HOME = os.path.expanduser("~")
GGUF_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HOME, "models/gguf")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HOME, "models/hf")
LLAMA = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HOME, "src/llama.cpp-b12774")
sys.path.insert(0, os.path.join(LLAMA, "gguf-py"))
import gguf  # noqa: E402

STAGE = {
    "attn_norm.weight": "attn_norm.weight", "ffn_norm.weight": "ffn_norm.weight", "attn_sinks.weight": "attn.attn_sink",
    "attn_q_a.weight": "attn.wq_a.weight", "attn_q_a_norm.weight": "attn.q_norm.weight", "attn_q_b.weight": "attn.wq_b.weight",
    "attn_kv.weight": "attn.wkv.weight", "attn_kv_a_norm.weight": "attn.kv_norm.weight", "attn_output_a.weight": "attn.wo_a.weight",
    "attn_output_b.weight": "attn.wo_b.weight", "hc_attn_fn.weight": "hc_attn_fn", "hc_attn_base.weight": "hc_attn_base",
    "hc_attn_scale.weight": "hc_attn_scale", "hc_ffn_fn.weight": "hc_ffn_fn", "hc_ffn_base.weight": "hc_ffn_base",
    "hc_ffn_scale.weight": "hc_ffn_scale", "ffn_gate_inp.weight": "ffn.gate.weight", "exp_probs_b.bias": "ffn.gate.bias",
    "ffn_gate_shexp.weight": "ffn.shared_experts.w1.weight", "ffn_down_shexp.weight": "ffn.shared_experts.w2.weight",
    "ffn_up_shexp.weight": "ffn.shared_experts.w3.weight",
}
EXPERTS = {"ffn_gate_exps.weight": "w1", "ffn_down_exps.weight": "w2", "ffn_up_exps.weight": "w3"}


def write_safetensors(path, tensors):
    header, offset, blobs = {}, 0, []
    for name, array in tensors.items():
        data = np.ascontiguousarray(array, dtype=np.float32).tobytes()
        header[name] = {"dtype": "F32", "shape": list(array.shape), "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
        blobs.append(data)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for blob in blobs:
            f.write(blob)


def field(reader, key):
    f = reader.fields[key]
    value = f.contents()
    return value


def convert(variant):
    v41 = variant == "dsv41"
    path = os.path.join(GGUF_DIR, f"tiny-random-dspark-{variant}-f32.gguf")
    reader = gguf.GGUFReader(path)
    a = "dflash."
    stages = int(field(reader, a + "block_count"))
    last = stages - 1
    taps = [int(t) for t in field(reader, a + "target_layers")]
    t = {}
    for tensor in reader.tensors:
        name, data = tensor.name, np.array(tensor.data, dtype=np.float32)
        if name.startswith("blk."):
            _, il, rest = name.split(".", 2)
            p = f"mtp.{il}."
            if rest in EXPERTS:
                for e in range(data.shape[0]):
                    t[f"{p}ffn.experts.{e}.{EXPERTS[rest]}.weight"] = data[e]
            else:
                t[p + STAGE[rest]] = data
            if v41 and rest == "exp_probs_b.bias":
                t[p + "ffn.gate.bias_vl"] = np.zeros_like(data)
            continue
        root = {"fc.weight": "mtp.0.main_proj.weight", "enc.output_norm.weight": "mtp.0.main_norm.weight",
                "output_norm.weight": f"mtp.{last}.norm.weight",
                "markov_w1.weight": f"mtp.{last}.markov_head." + ("embed.weight" if v41 else "markov_w1.weight"),
                "markov_w2.weight": f"mtp.{last}.markov_head." + ("head.weight" if v41 else "markov_w2.weight"),
                "conf_proj.weight": f"mtp.{last}.confidence_head.proj.weight", "conf_proj.bias": f"mtp.{last}.confidence_head.proj.bias",
                "output_hc_fn.weight": f"mtp.{last}.hc_head_fn", "output_hc_base.weight": f"mtp.{last}.hc_head_base",
                "output_hc_scale.weight": f"mtp.{last}.hc_head_scale"}
        t[root[name]] = data
    hidden = int(field(reader, a + "embedding_length"))
    t["norm.weight"] = np.ones(hidden, dtype=np.float32)              # the target's, skipped by the drafter
    t["layers.0.attn_norm.weight"] = np.ones(hidden, dtype=np.float32)

    experts = int(field(reader, a + "expert_count"))
    used = int(field(reader, a + "expert_used_count"))
    text = {
        "vocab_size": 151936, "hidden_size": hidden, "moe_intermediate_size": int(field(reader, a + "expert_feed_forward_length")),
        "num_hidden_layers": 6, "num_attention_heads": int(field(reader, a + "attention.head_count")), "num_key_value_heads": 1,
        "head_dim": int(field(reader, a + "attention.key_length")), "qk_rope_head_dim": int(field(reader, a + "rope.dimension_count")),
        "q_lora_rank": int(field(reader, a + "attention.q_lora_rank")), "o_lora_rank": int(field(reader, a + "attention.output_lora_rank")),
        "o_groups": int(field(reader, a + "attention.output_group_count")), "hidden_act": "silu",
        "swiglu_limit": float(field(reader, a + "swiglu_clamp_exp")[0]), "rms_norm_eps": float(field(reader, a + "attention.layer_norm_rms_epsilon")),
        "max_position_embeddings": int(field(reader, a + "context_length")), "rope_theta": float(field(reader, a + "rope.freq_base")),
        "rope_scaling": {"type": "yarn", "factor": 16, "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 64},
        "n_shared_experts": int(field(reader, a + "expert_shared_count")), "scoring_func": "sqrtsoftplus", "topk_method": "noaux_tc",
        "norm_topk_prob": bool(field(reader, a + "expert_weights_norm")), "routed_scaling_factor": float(field(reader, a + "expert_weights_scale")),
        "sliding_window": int(field(reader, a + "attention.sliding_window")), "compress_rope_theta": 160000,
        "compress_ratios": [0, 0, 4, 128, 4, 0, 0, 0, 0], "num_hash_layers": 1, "index_n_heads": 4, "index_head_dim": 16, "index_topk": 8,
        "hc_mult": int(field(reader, a + "hyper_connection.count")), "hc_sinkhorn_iters": int(field(reader, a + "hyper_connection.sinkhorn_iterations")),
        "hc_eps": float(field(reader, a + "hyper_connection.epsilon")), "tie_word_embeddings": False,
        "dspark_block_size": int(field(reader, a + "block_size")), "dspark_noise_token_id": int(field(reader, "tokenizer.ggml.mask_token_id")),
        "dspark_markov_rank": int(t[f"mtp.{last}.markov_head." + ("embed.weight" if v41 else "markov_w1.weight")].shape[1]),
    }
    if v41:
        text.update({"model_type": "deepseek_v41_text", "n_routed_experts": 2 * experts, "num_experts_per_tok": used + 1,
                     "num_nextn_predict_layers": stages, "dspark_target_layer_ids": taps, "dspark_n_routed_experts": experts,
                     "dspark_num_experts_per_tok": used})
        config = {"architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41", "bos_token_id": 0, "eos_token_id": 1,
                  "text_config": text, "vision_config": {"model_type": "deepseek_v41_vision", "num_hidden_layers": 1}}
    else:
        text.update({"n_routed_experts": experts, "num_experts_per_tok": used, "num_nextn_predict_layers": 1,
                     "dspark_target_layer_ids": [i - 1 for i in taps]})
        config = {"architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4", "bos_token_id": 0, "eos_token_id": 1, **text}
    out = os.path.join(OUT, f"tiny-random-dspark-{variant}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=1)
    write_safetensors(os.path.join(out, "model.safetensors"), t)
    print(f"wrote {out} ({len(t)} tensors, {stages} stages)")


for v in ("dsv4", "dsv41"):
    convert(v)
