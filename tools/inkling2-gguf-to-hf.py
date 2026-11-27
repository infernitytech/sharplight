"""Writes the weights of an inkling2 GGUF (dequantized to f32 with gguf-py, per-tensor / per-expert .scale multipliers applied) as an
Inkling-2-Small checkpoint in the release's model.llm.* layout (experts unquantized, w13 interleaved), with the config (quantization_config
dropped) and tokenizer of a reference checkpoint directory: transformers then runs exactly the GGUF's weights (the reference of the GGUF
case of LogprobReferenceTests, #85).

    PYTHONPATH=<llama.cpp>/gguf-py python -I tools/inkling2-gguf-to-hf.py <model.gguf> <checkpoint dir with config.json> <out dir>
"""
import json, os, re, shutil, struct, sys
import numpy as np
import gguf
from gguf.quants import dequantize
src, ref_dir, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
r = gguf.GGUFReader(src)
T = {t.name: t for t in r.tensors}
def g(name):
    t = T[name]
    v = dequantize(t.data, t.tensor_type).reshape([int(x) for x in reversed(t.shape)]).astype(np.float32)
    s = name[:-len(".weight")] + ".scale"
    if s in T:
        sc = dequantize(T[s].data, T[s].tensor_type).astype(np.float32)
        v = v * sc.reshape([-1] + [1] * (v.ndim - 1))
    return v
cfg = json.load(open(os.path.join(ref_dir, "config.json")))
cfg.pop("quantization_config", None)
local = set(cfg["text_config"]["local_layer_ids"])
plan = []  # (hf name, producer)
plan += [("model.llm.embed.weight", lambda: g("token_embd.weight")), ("model.llm.embed_norm.weight", lambda: g("token_embd_norm.weight")),
         ("model.llm.unembed.weight", lambda: g("output.weight")), ("model.llm.norm.weight", lambda: g("output_norm.weight")),
         ("model.llm.attn_res.output_query", lambda: g("output_res_query.weight"))]
L = cfg["text_config"]["num_hidden_layers"]
ren = {"attn_q": "attn.wq_du.weight", "attn_k": "attn.wk_dv.weight", "attn_v": "attn.wv_dv.weight", "attn_output": "attn.wo_ud.weight",
       "attn_gate": "attn.gate_attn.weight", "attn_rel": "attn.wr_du.weight", "attn_sink_proj": "attn.attn_sink_proj.weight",
       "attn_q_clip": "attn.q_l2_clip.scale", "attn_rel_clip": "attn.rel_l2_clip.scale", "attn_norm": "attn_norm.weight",
       "attn_q_inp_norm": "q_input_norm.weight", "attn_k_inp_norm": "k_input_norm.weight", "attn_v_inp_norm": "v_input_norm.weight",
       "ffn_norm": "mlp_norm.weight", "ffn_gate_inp": "mlp.gate.weight", "attn_k_conv_proj": "attn.k_sconv.weight_proj",
       "attn_v_conv_proj": "attn.v_sconv.weight_proj"}
for i in range(L):
    p = f"model.llm.layers.{i}."
    for k, v in ren.items():
        if f"blk.{i}.{k}.weight" in T:
            plan.append((p + v, (lambda n: lambda: g(n))(f"blk.{i}.{k}.weight")))
    plan.append((p + "mlp.gate.bias", (lambda n: lambda: g(n))(f"blk.{i}.exp_probs_b.bias")))
    plan.append((p + "attn.rel_logits_proj.proj", (lambda n: lambda: np.ascontiguousarray(g(n).T))(f"blk.{i}.attn_rel_bias.weight")))
    for kv in "kv":
        n = f"blk.{i}.attn_{kv}_conv.weight"
        if i in local:
            plan.append((p + f"attn.{kv}_sconv.weight", (lambda n: lambda: g(n)[:, None, :])(n)))
        else:
            plan.append((p + f"attn.{kv}_sconv.static_w", (lambda n: lambda: np.ascontiguousarray(g(n).T[::-1]))(n)))
    plan.append((p + "attn_sconv.weight", (lambda n: lambda: g(n)[:, None, :])(f"blk.{i}.attn_post_conv.weight")))
    plan.append((p + "mlp_sconv.weight", (lambda n: lambda: g(n)[:, None, :])(f"blk.{i}.ffn_post_conv.weight")))
    def w13(n):
        v = g(n)
        e, two_n, h = v.shape
        return np.ascontiguousarray(v.reshape(e, 2, two_n // 2, h).transpose(0, 2, 1, 3).reshape(e, two_n, h))
    plan.append((p + "mlp.experts.w13_weight", (lambda n: lambda: w13(n))(f"blk.{i}.ffn_gate_up_exps.weight")))
    plan.append((p + "mlp.experts.w2_weight", (lambda n: lambda: g(n))(f"blk.{i}.ffn_down_exps.weight")))
    if f"blk.{i}.attn_res_query.weight" in T:
        plan.append((f"model.llm.attn_res.attn_queries.{i - 1}", (lambda n: lambda: g(n))(f"blk.{i}.attn_res_query.weight")))
    plan.append((f"model.llm.attn_res.mlp_queries.{i}", (lambda n: lambda: g(n))(f"blk.{i}.ffn_res_query.weight")))
# shapes from the GGUF (cheap: only the shapes of a few computed transforms differ)
header, offset, shapes = {}, 0, []
for name, make in plan:
    v = make(); shapes.append(v.shape)
    header[name] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [offset, offset + v.size * 4]}; offset += v.size * 4
    del v
blob = json.dumps(header).encode(); blob += b" " * ((8 - len(blob) % 8) % 8)
with open(os.path.join(out, "model.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(blob))); f.write(blob)
    for name, make in plan:
        f.write(np.ascontiguousarray(make(), dtype=np.float32).tobytes())
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
for n in os.listdir(ref_dir):
    if n not in ("config.json", "model.safetensors", "hf_quant_config.json") and os.path.isfile(os.path.join(ref_dir, n)):
        shutil.copy(os.path.join(ref_dir, n), out)
print("wrote", out, len(plan), "tensors", offset / 1e9, "GB")
