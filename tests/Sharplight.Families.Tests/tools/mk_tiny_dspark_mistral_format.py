#!/usr/bin/env python3
"""Writes the tiny Mistral Large 4 DSpark drafter of `DSPARK_VARIANT=mistral4 mk_tiny_dspark.py` (#740) in Mistral's native form (#814): params.json
with the `mtp` block and consolidated.safetensors with the `mtp_dspark.*` tensors, as mistralai/Mistral-Large-4-1T-A52B ships its drafter (Mistral
names: `attention.wq`, `wkv_a_with_mqa`, `kv_a_norm`, `wkv_b` = per head [k_b rows (nope), v_b rows (v)] x latent, `wo`, `attention_norm`, `ffn_norm`,
`feed_forward.w1/w2/w3`; `backbone.{target_projection,target_norm,final_norm,mask_embedding}`, `autoregressive_head.{embedding,output,joint_proj}`).

Two folders in OUT_HF_DIR, both with the weights of tiny-random-dspark-mistral4-f32.gguf (f32):
- tiny-random-dspark-mistral4-native: yarn.apply_scale true, which llama.cpp's converter would write as yarn_log_multiplier 0 (the magnitude
  0.1 ln(factor) + 1 of the hand-written GGUF and its reference drafts), so it drafts exactly as that GGUF. llama.cpp's converter itself refuses
  apply_scale true (MistralLarge4Model asserts it off).
- tiny-random-dspark-mistral4-native-noscale: yarn.apply_scale false (the released form), converted with llama.cpp's own converter
  (convert_hf_to_gguf.py --mistral-format --dspark --outtype f32) into OUT_GGUF_DIR/tiny-random-dspark-mistral4-native-noscale-f32.gguf. The
  converter's tokenizer step (mistral_common + tekken.json) is replaced by the mask token alone: the drafter uses its target's tokenizer.

Usage: mk_tiny_dspark_mistral_format.py [OUT_HF_DIR] [OUT_GGUF_DIR] [LLAMA_CPP_DIR]
       (defaults ~/models/hf, ~/models/gguf, ~/src/llama.cpp-b12774). Needs numpy, torch, safetensors and the llama.cpp checkout.
"""
import json
import os
import runpy
import sys

import numpy as np

HOME = os.path.expanduser("~")
OUT_HF = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HOME, "models/hf")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HOME, "models/gguf")
LLAMA = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HOME, "src/llama.cpp-b12774")
sys.path.insert(0, os.path.join(LLAMA, "gguf-py"))
import gguf  # noqa: E402
from safetensors.numpy import save_file  # noqa: E402

SOURCE = os.path.join(OUT, "tiny-random-dspark-mistral4-f32.gguf")
# mk_tiny_dspark.py's mistral4 constants.
LAT, NOPE, ROPE, VDIM = 32, 16, 16, 16
HIDDEN, LAYERS, HEADS, FFN, RANK, BLOCK = 64, 2, 4, 128, 8, 8
TAPS = [1, 3, 5]   # layer-input ids; params.json names layer outputs
WINDOW, THETA, EPS, SOFTCAP, VOCAB = 4096, 1000000.0, 1e-6, 8.0, 151936
YARN = {"original_max_position_embeddings": 32, "factor": 4, "beta": 32, "alpha": 1}

ROOT = {"fc.weight": "backbone.target_projection.weight", "enc.output_norm.weight": "backbone.target_norm.weight",
        "output_norm.weight": "backbone.final_norm.weight", "mask_embd.weight": "backbone.mask_embedding",
        "markov_w1.weight": "autoregressive_head.embedding.weight", "markov_w2.weight": "autoregressive_head.output.weight",
        "joint_proj.weight": "autoregressive_head.joint_proj.weight", "joint_proj.bias": "autoregressive_head.joint_proj.bias"}
LAYER = {"attn_norm.weight": "attention_norm.weight", "attn_q.weight": "attention.wq.weight",
         "attn_kv_a_mqa.weight": "attention.wkv_a_with_mqa.weight", "attn_kv_a_norm.weight": "attention.kv_a_norm.weight",
         "attn_output.weight": "attention.wo.weight", "ffn_norm.weight": "ffn_norm.weight", "ffn_gate.weight": "feed_forward.w1.weight",
         "ffn_down.weight": "feed_forward.w2.weight", "ffn_up.weight": "feed_forward.w3.weight"}


def params(apply_scale):
    # mistralai/Mistral-Large-4-1T-A52B's params.json, shrunk; the target keys the converter's MistralLarge4Model / MistralMoeModel read are present.
    return {
        "dim": HIDDEN, "n_layers": 6, "head_dim": NOPE + ROPE, "hidden_dim": FFN, "n_heads": HEADS, "n_kv_heads": HEADS, "rope_theta": THETA,
        "norm_eps": EPS, "vocab_size": VOCAB, "tied_embeddings": False, "max_position_embeddings": 4096, "ragged_attention": None,
        "nope": "rope", "softmax_tanh_gating": SOFTCAP, "llama_4_scaling": None, "q_lora_rank": None, "qk_rope_head_dim": ROPE,
        "qk_nope_head_dim": NOPE, "kv_lora_rank": LAT, "v_head_dim": VDIM,
        "dsa": {"topk": 8, "n_heads": 2, "head_dim": 16, "rope_head_dim": ROPE, "match_nope": True, "ssmax_scaling": True, "norm_eps": 1e-6,
                "sharing": "full"},
        "yarn": {**YARN, "apply_scale": apply_scale},
        "moe": {"route_every_n": 1, "first_k_dense_replace": 1, "num_experts": 4, "num_experts_per_tok": 2, "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1, "routed_scale": 1.0, "expert_hidden_dim": 32, "num_shared_experts": 1},
        "mtp": {"n_layers": LAYERS, "depth": BLOCK, "ragged_attention": ",".join([str(WINDOW)] * LAYERS),
                "target_activation_layers": ",".join(str(t - 1) for t in TAPS), "norm_strategy": "eagle",
                "dspark": {"markov_rank": RANK, "head_type": "rnn", "draft_input": "position_specific"}},
    }


def tensors():
    reader = gguf.GGUFReader(SOURCE)
    w = {t.name: np.array(t.data, dtype=np.float32).reshape([int(d) for d in reversed(t.shape)]) for t in reader.tensors}
    out = {}
    for name, a in w.items():
        if name in ROOT:
            out["mtp_dspark." + ROOT[name]] = a
            continue
        blk, il, suffix = name.split(".", 2)
        p = f"mtp_dspark.backbone.layers.{il}."
        if suffix in LAYER:
            out[p + LAYER[suffix]] = a
    for il in range(LAYERS):
        k_b = w[f"blk.{il}.attn_k_b.weight"]          # [heads, latent, nope] (ggml {nope, latent, heads})
        v_b = w[f"blk.{il}.attn_v_b.weight"]          # [heads, v, latent]
        kv = np.concatenate([k_b.transpose(0, 2, 1), v_b], axis=1)   # [heads, nope + v, latent]
        out[f"mtp_dspark.backbone.layers.{il}.attention.wkv_b.weight"] = kv.reshape(HEADS * (NOPE + VDIM), LAT)
    return {k: np.ascontiguousarray(v) for k, v in out.items()}


def write(folder, apply_scale):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "params.json"), "w") as f:
        json.dump(params(apply_scale), f, indent=2)
    save_file(tensors(), os.path.join(folder, "consolidated.safetensors"))
    print(f"wrote {folder}")


def convert(folder, outfile):
    import conversion
    import conversion.base as base
    from conversion.mistral4 import MistralLarge4DSparkModel

    # No mistral_common / tekken.json here: the drafter's GGUF needs only the mask token (its target brings the vocabulary).
    base._mistral_common_installed = True
    conversion._mistral_common_installed = True
    MistralLarge4DSparkModel.set_vocab = lambda self: self.gguf_writer.add_mask_token_id(0)
    sys.argv = ["convert_hf_to_gguf.py", folder, "--mistral-format", "--dspark", "--outtype", "f32", "--outfile", outfile]
    runpy.run_path(os.path.join(LLAMA, "convert_hf_to_gguf.py"), run_name="__main__")


def main():
    write(os.path.join(OUT_HF, "tiny-random-dspark-mistral4-native"), True)
    noscale = os.path.join(OUT_HF, "tiny-random-dspark-mistral4-native-noscale")
    write(noscale, False)
    sys.path.insert(0, LLAMA)
    convert(noscale, os.path.join(OUT, "tiny-random-dspark-mistral4-native-noscale-f32.gguf"))


main()
