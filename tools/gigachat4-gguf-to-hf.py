"""Writes the weights of a gigachat4 GGUF (ai-sage's layout, e.g. a cut from tools/truncate-gguf-remote.py; dequantized to f32 with gguf-py) as a
GigaChat4 checkpoint in the release's HF layout, with the config (layer count, full-attention layers and expert count taken from the GGUF,
quantization_config and the NextN layer dropped), remote code and tokenizer of a reference checkpoint directory: transformers then runs exactly
the GGUF's weights (tests/Sharplight.Families.Tests/tools/hf_greedy_reference.py on the output directory).

    python -I tools/gigachat4-gguf-to-hf.py <model.gguf> <checkpoint dir with config.json, *.py, tokenizer> <out dir>
"""
import json
import os
import shutil
import sys

import numpy as np
import gguf
from gguf.quants import dequantize

src, ref_dir, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
r = gguf.GGUFReader(src)
T = {t.name: t for t in r.tensors}
A = "gigachat4."


def field(name):
    f = r.fields[A + name]
    vals = [f.parts[i] for i in f.data]
    return [v.tolist()[0] if hasattr(v, "tolist") else v for v in vals]


def g(name):
    t = T[name]
    return dequantize(t.data, t.tensor_type).reshape([int(x) for x in reversed(t.shape)]).astype(np.float32)


cfg = json.load(open(os.path.join(ref_dir, "config.json")))
cfg.pop("quantization_config", None)
L = field("block_count")[0] - (field("nextn_predict_layers")[0] if A + "nextn_predict_layers" in r.fields else 0)
recurrent = field("attention.recurrent_layers")[:L]
full = [il for il in range(L) if not recurrent[il]]
E = field("expert_count")[0]
cfg.update(num_hidden_layers=L, full_attention_layers=full, n_routed_experts=E, num_nextn_predict_layers=0, return_dict=True,
           num_experts_per_tok=min(cfg["num_experts_per_tok"], E))
H, nope, vd, rank = cfg["num_attention_heads"], cfg["qk_nope_head_dim"], cfg["v_head_dim"], cfg["kv_lora_rank"]
hk, hv, dk, dv = cfg["linear_num_key_heads"], cfg["linear_num_value_heads"], cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
rep = hv // hk

# Tensors are streamed to a data file one at a time (a cut's f32 embedding and head alone are 2.6 GB), then the safetensors header is
# written in front of them.
entries = {}
data_path = os.path.join(out, "model.safetensors.data")
data = open(data_path, "wb")


def emit(name, value):
    value = np.ascontiguousarray(value, dtype=np.float32)
    start = data.tell()
    data.write(value.tobytes())
    entries[name] = {"dtype": "F32", "shape": list(value.shape), "data_offsets": [start, data.tell()]}


def norm(hf_base, gguf_base):
    emit(hf_base + ".weight", g(gguf_base + ".weight"))
    emit(hf_base + ".gate_up_projection.weight", g(gguf_base + "_gate_up.weight"))
    emit(hf_base + ".gate_down_projection.weight", g(gguf_base + "_gate_down.weight"))


emit("model.embed_tokens.weight", g("token_embd.weight"))
emit("lm_head.weight", g("output.weight"))
norm("model.norm", "output_norm")
for il in range(L):
    p, b = f"model.layers.{il}.", f"blk.{il}."
    norm(p + "input_layernorm", b + "attn_norm")
    norm(p + "post_self_attn_layernorm", b + "post_attention_norm")
    norm(p + "post_attention_layernorm", b + "ffn_norm")
    norm(p + "post_feedforward_layernorm", b + "post_ffw_norm")
    a = p + "self_attn."
    if il in full:
        norm(a + "q_a_layernorm", b + "attn_q_a_norm")
        norm(a + "kv_a_layernorm", b + "attn_kv_a_norm")
        emit(a + "q_a_proj.weight", g(b + "attn_q_a.weight"))
        emit(a + "q_b_proj.weight", g(b + "attn_q_b.weight"))
        emit(a + "kv_a_proj_with_mqa.weight", g(b + "attn_kv_a_mqa.weight"))
        kb = g(b + "attn_k_b.weight")   # [H, latent, nope]
        vb = g(b + "attn_v_b.weight")   # [H, v, latent]
        emit(a + "kv_b_proj.weight", np.concatenate([kb.transpose(0, 2, 1), vb], axis=1).reshape(H * (nope + vd), rank))
        emit(a + "o_proj.weight", g(b + "attn_output.weight"))
        emit(a + "gate_proj.weight", g(b + "attn_gate.weight"))
        emit(a + "indexer.wq_b.weight", g(b + "indexer.attn_q_b.weight"))
        emit(a + "indexer.wk.weight", g(b + "indexer.attn_k.weight"))
        emit(a + "indexer.k_norm.weight", g(b + "indexer.k_norm.weight"))
        emit(a + "indexer.weights_proj.weight", g(b + "indexer.proj.weight"))
    else:
        qkv = g(b + "attn_qkv.weight")
        hidden = qkv.shape[1]
        q = qkv[:hk * dk].reshape(hk, dk, hidden)
        k = qkv[hk * dk:2 * hk * dk].reshape(hk, dk, hidden)
        v = qkv[2 * hk * dk:].reshape(hk, rep * dv, hidden)
        z = g(b + "attn_gate.weight").reshape(hk, rep * dv, hidden)
        emit(a + "in_proj_qkvz.weight", np.concatenate([q, k, v, z], axis=1).reshape(-1, hidden))
        beta = g(b + "ssm_beta.weight").reshape(hk, rep, hidden)
        alpha = g(b + "ssm_alpha.weight").reshape(hk, rep, hidden)
        emit(a + "in_proj_ba.weight", np.concatenate([beta, alpha], axis=1).reshape(-1, hidden))
        conv = g(b + "ssm_conv1d.weight")
        emit(a + "conv1d.weight", conv.reshape(conv.shape[0], 1, conv.shape[1]))
        emit(a + "A_log", np.log(-g(b + "ssm_a")))
        emit(a + "dt_bias", g(b + "ssm_dt.bias"))
        emit(a + "norm.weight", g(b + "ssm_norm.weight"))
        emit(a + "out_proj.weight", g(b + "ssm_out.weight"))
    m = p + "mlp."
    if b + "ffn_gate_inp.weight" in T:
        emit(m + "gate.weight", g(b + "ffn_gate_inp.weight"))
        emit(m + "gate.e_score_correction_bias", g(b + "exp_probs_b.bias"))
        for kind in ("gate", "up", "down"):
            bank = g(b + f"ffn_{kind}_exps.weight")
            for e in range(E):
                emit(m + f"experts.{e}.{kind}_proj.weight", np.ascontiguousarray(bank[e]))
            emit(m + f"shared_experts.{kind}_proj.weight", g(b + f"ffn_{kind}_shexp.weight"))
    else:
        for kind in ("gate", "up", "down"):
            emit(m + f"{kind}_proj.weight", g(b + f"ffn_{kind}.weight"))

data.close()
header = json.dumps(entries).encode()
header += b" " * (-len(header) % 8)
with open(os.path.join(out, "model.safetensors"), "wb") as f, open(data_path, "rb") as d:
    f.write(len(header).to_bytes(8, "little"))
    f.write(header)
    shutil.copyfileobj(d, f, 1 << 24)
os.remove(data_path)
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
for name in os.listdir(ref_dir):
    if name.endswith(".py") or name.startswith("tokenizer") or name in ("generation_config.json", "chat_template.jinja"):
        shutil.copy(os.path.join(ref_dir, name), os.path.join(out, name))
print("wrote", out, L, "layers", full, E, "experts")
