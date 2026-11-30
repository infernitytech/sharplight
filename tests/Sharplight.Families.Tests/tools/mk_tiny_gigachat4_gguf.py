"""Writes a GigaChat4 HF checkpoint (tiny-random-gigachat4 from mk_tiny_remote_code.py) as an f32 GGUF in the layout of ai-sage's own converter
(the `gigachat4` architecture of ai-sage/GigaChat4-37B-A4B-GGUF; llama.cpp has no converter for it). Keys and tensor names follow the released
Q4_K_M file. The multi-token-prediction layer (model.layers.{num_hidden_layers}.*, from mk_tiny_gigachat4_mtp.py) becomes blk.{num_hidden_layers}
with the nextn.* tensors when the checkpoint has it.

Usage: python mk_tiny_gigachat4_gguf.py <hf_dir> <out.gguf>        (needs gguf, numpy, safetensors)
"""
import json
import os
import sys

import numpy as np
from gguf import GGUFWriter
from safetensors.numpy import load_file


def bf16_to_f32(raw):
    return (raw.astype(np.uint32) << 16).view(np.float32)


def main():
    src, out = sys.argv[1], sys.argv[2]
    c = json.load(open(os.path.join(src, "config.json")))
    # safetensors.numpy cannot read bf16: load the raw bytes as uint16 through the header.
    tensors = {}
    path = os.path.join(src, "model.safetensors")
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
        data = f.read()
    for name, m in header.items():
        if name == "__metadata__":
            continue
        a, b = m["data_offsets"]
        raw = np.frombuffer(data[a:b], {"BF16": np.uint16, "F32": np.float32}[m["dtype"]])
        tensors[name] = (bf16_to_f32(raw) if m["dtype"] == "BF16" else raw.astype(np.float32)).reshape(m["shape"])

    L = c["num_hidden_layers"]
    full = set(c["full_attention_layers"])
    hk, hv, dk, dv = c["linear_num_key_heads"], c["linear_num_value_heads"], c["linear_key_head_dim"], c["linear_value_head_dim"]
    H, nope, rope, vd, rank = c["num_attention_heads"], c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"], c["kv_lora_rank"]
    arch = "gigachat4"
    w = GGUFWriter(out, arch)
    w.add_name("tiny-random-gigachat4")
    w.add_uint32(f"{arch}.norm_gate_rank", 16)
    w.add_uint32(f"{arch}.block_count", L + 1)   # the NextN block counts (even when the checkpoint has none)
    w.add_uint32(f"{arch}.nextn_predict_layers", 1)
    w.add_uint32(f"{arch}.context_length", c["max_position_embeddings"])
    w.add_uint32(f"{arch}.embedding_length", c["hidden_size"])
    w.add_uint32(f"{arch}.feed_forward_length", c["intermediate_size"])
    w.add_uint32(f"{arch}.attention.head_count", H)
    w.add_uint32(f"{arch}.attention.head_count_kv", 1)
    rs = c.get("rope_scaling") or c["rope_parameters"]   # transformers 5 saves rope_parameters (with rope_theta)
    w.add_string(f"{arch}.rope.scaling.type", "yarn")
    w.add_float32(f"{arch}.rope.scaling.factor", rs["factor"])
    w.add_uint32(f"{arch}.rope.scaling.original_context_length", rs["original_max_position_embeddings"])
    w.add_float32(f"{arch}.rope.scaling.yarn_beta_fast", rs["beta_fast"])
    w.add_float32(f"{arch}.rope.scaling.yarn_beta_slow", rs["beta_slow"])
    w.add_float32(f"{arch}.rope.scaling.yarn_log_multiplier", 0.1 * rs["mscale_all_dim"])
    w.add_float32(f"{arch}.rope.freq_base", c.get("rope_theta") or rs["rope_theta"])
    w.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", c["rms_norm_eps"])
    w.add_uint32(f"{arch}.expert_count", c["n_routed_experts"])
    w.add_uint32(f"{arch}.expert_used_count", c["num_experts_per_tok"])
    w.add_uint32(f"{arch}.expert_group_count", c["n_group"])
    w.add_uint32(f"{arch}.expert_group_used_count", c["topk_group"])
    w.add_uint32(f"{arch}.expert_gating_func", 2)
    w.add_uint32(f"{arch}.leading_dense_block_count", c["first_k_dense_replace"])
    w.add_uint32(f"{arch}.vocab_size", c["vocab_size"])
    w.add_uint32(f"{arch}.attention.q_lora_rank", c["q_lora_rank"])
    w.add_uint32(f"{arch}.attention.kv_lora_rank", rank)
    w.add_uint32(f"{arch}.attention.key_length", rank + rope)
    w.add_uint32(f"{arch}.attention.value_length", rank)
    w.add_uint32(f"{arch}.attention.key_length_mla", nope + rope)
    w.add_uint32(f"{arch}.attention.value_length_mla", vd)
    w.add_uint32(f"{arch}.expert_feed_forward_length", c["moe_intermediate_size"])
    w.add_uint32(f"{arch}.expert_shared_count", c["n_shared_experts"])
    w.add_float32(f"{arch}.expert_weights_scale", c["routed_scaling_factor"])
    w.add_bool(f"{arch}.expert_weights_norm", c["norm_topk_prob"])
    w.add_uint32(f"{arch}.rope.dimension_count", rope)
    w.add_uint32(f"{arch}.attention.indexer.head_count", c["index_n_heads"])
    w.add_uint32(f"{arch}.attention.indexer.key_length", c["index_head_dim"])
    w.add_uint32(f"{arch}.attention.indexer.top_k", c["index_topk"])
    w.add_uint32(f"{arch}.expert_shared_feed_forward_length", c["moe_intermediate_size"] * c["n_shared_experts"])
    w.add_uint32(f"{arch}.ssm.conv_kernel", c["linear_conv_kernel_dim"])
    w.add_uint32(f"{arch}.ssm.state_size", dk)
    w.add_uint32(f"{arch}.ssm.group_count", hk)
    w.add_uint32(f"{arch}.ssm.time_step_rank", hv)
    w.add_uint32(f"{arch}.ssm.inner_size", hv * dv)
    w.add_array(f"{arch}.attention.recurrent_layers", [il not in full for il in range(L)] + [False])
    w.add_array(f"{arch}.swiglu_clamp_exp", [float(c["swiglu_limit"])] * (L + 1))
    w.add_array(f"{arch}.swiglu_clamp_shexp", [float(c["swiglu_limit"])] * (L + 1))
    w.add_array(f"{arch}.attention.indexer.types", [il in full for il in range(L)])
    w.add_float32(f"{arch}.final_logit_softcapping", c["final_logit_softcapping"])

    # Tokenizer (byte-level BPE) from tokenizer.json.
    tok = json.load(open(os.path.join(src, "tokenizer.json")))
    vocab = dict(tok["model"]["vocab"])
    special = set()
    for added in tok.get("added_tokens", []):
        vocab[added["content"]] = added["id"]
        if added.get("special"):
            special.add(added["id"])
    tokens = [None] * c["vocab_size"]
    for t, i in vocab.items():
        if i < len(tokens):
            tokens[i] = t
    tokens = [t if t is not None else f"[PAD{i}]" for i, t in enumerate(tokens)]
    merges = [m if isinstance(m, str) else " ".join(m) for m in tok["model"]["merges"]]
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("gigachat4")
    w.add_token_list(tokens)
    w.add_token_types([3 if i in special else 1 for i in range(len(tokens))])
    w.add_token_merges(merges)
    w.add_bos_token_id(c["bos_token_id"])
    w.add_eos_token_id(c["eos_token_id"])
    w.add_pad_token_id(c["pad_token_id"])
    w.add_add_bos_token(True)
    template = os.path.join(src, "chat_template.jinja")
    if os.path.exists(template):
        w.add_chat_template(open(template).read())

    def put(name, x):
        w.add_tensor(name, np.ascontiguousarray(x, dtype=np.float32))

    def norm(gguf_base, hf_base):
        put(gguf_base + ".weight", tensors[hf_base + ".weight"])
        put(gguf_base + "_gate_up.weight", tensors[hf_base + ".gate_up_projection.weight"])
        put(gguf_base + "_gate_down.weight", tensors[hf_base + ".gate_down_projection.weight"])

    put("token_embd.weight", tensors["model.embed_tokens.weight"])
    norm("output_norm", "model.norm")
    put("output.weight", tensors["lm_head.weight"])
    r = hv // hk
    nextn = f"model.layers.{L}.eh_proj.weight" in tensors
    for il in range(L + 1 if nextn else L):
        p, g = f"model.layers.{il}.", f"blk.{il}."
        if il == L:
            norm(g + "nextn.enorm", p + "enorm")
            norm(g + "nextn.hnorm", p + "hnorm")
            norm(g + "nextn.shared_head_norm", p + "shared_head.norm")
            put(g + "nextn.eh_proj.weight", tensors[p + "eh_proj.weight"])
            put(g + "nextn.embed_tokens.weight", tensors[p + "embed_tokens.weight"])
            put(g + "nextn.shared_head_head.weight", tensors[p + "shared_head.head.weight"])
        norm(g + "attn_norm", p + "input_layernorm")
        norm(g + "post_attention_norm", p + "post_self_attn_layernorm")
        norm(g + "ffn_norm", p + "post_attention_layernorm")
        norm(g + "post_ffw_norm", p + "post_feedforward_layernorm")
        a = p + "self_attn."
        if il in full or il == L:
            norm(g + "attn_q_a_norm", a + "q_a_layernorm")
            norm(g + "attn_kv_a_norm", a + "kv_a_layernorm")
            put(g + "attn_q_a.weight", tensors[a + "q_a_proj.weight"])
            put(g + "attn_q_b.weight", tensors[a + "q_b_proj.weight"])
            put(g + "attn_kv_a_mqa.weight", tensors[a + "kv_a_proj_with_mqa.weight"])
            kvb = tensors[a + "kv_b_proj.weight"].reshape(H, nope + vd, rank)
            put(g + "attn_k_b.weight", kvb[:, :nope, :].transpose(0, 2, 1))   # [H, latent, nope]
            put(g + "attn_v_b.weight", kvb[:, nope:, :])                      # [H, v, latent]
            put(g + "attn_output.weight", tensors[a + "o_proj.weight"])
            put(g + "attn_gate.weight", tensors[a + "gate_proj.weight"])
            if a + "indexer.wq_b.weight" in tensors:
                put(g + "indexer.attn_q_b.weight", tensors[a + "indexer.wq_b.weight"])
                put(g + "indexer.attn_k.weight", tensors[a + "indexer.wk.weight"])
                put(g + "indexer.k_norm.weight", tensors[a + "indexer.k_norm.weight"])
                put(g + "indexer.proj.weight", tensors[a + "indexer.weights_proj.weight"])
        else:
            qkvz = tensors[a + "in_proj_qkvz.weight"].reshape(hk, 2 * dk + 2 * r * dv, -1)
            q, k = qkvz[:, :dk], qkvz[:, dk:2 * dk]
            v, z = qkvz[:, 2 * dk:2 * dk + r * dv], qkvz[:, 2 * dk + r * dv:]
            hidden = qkvz.shape[-1]
            put(g + "attn_qkv.weight", np.concatenate([q.reshape(-1, hidden), k.reshape(-1, hidden), v.reshape(-1, hidden)]))
            put(g + "attn_gate.weight", z.reshape(-1, hidden))
            ba = tensors[a + "in_proj_ba.weight"].reshape(hk, 2 * r, -1)
            put(g + "ssm_beta.weight", ba[:, :r].reshape(hv, -1))
            put(g + "ssm_alpha.weight", ba[:, r:].reshape(hv, -1))
            put(g + "ssm_conv1d.weight", tensors[a + "conv1d.weight"].reshape(tensors[a + "conv1d.weight"].shape[0], -1))
            put(g + "ssm_a", -np.exp(tensors[a + "A_log"]))
            put(g + "ssm_dt.bias", tensors[a + "dt_bias"])
            put(g + "ssm_norm.weight", tensors[a + "norm.weight"])
            put(g + "ssm_out.weight", tensors[a + "out_proj.weight"])
        m = p + "mlp."
        if il < c["first_k_dense_replace"] or il == L:
            for kind in ("gate", "up", "down"):
                put(g + f"ffn_{kind}.weight", tensors[m + f"{kind}_proj.weight"])
        else:
            put(g + "ffn_gate_inp.weight", tensors[m + "gate.weight"])
            put(g + "exp_probs_b.bias", tensors[m + "gate.e_score_correction_bias"])
            E = c["n_routed_experts"]
            for kind in ("gate", "up", "down"):
                put(g + f"ffn_{kind}_exps.weight", np.stack([tensors[m + f"experts.{e}.{kind}_proj.weight"] for e in range(E)]))
                put(g + f"ffn_{kind}_shexp.weight", tensors[m + f"shared_experts.{kind}_proj.weight"])

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("wrote", out)


if __name__ == "__main__":
    main()
