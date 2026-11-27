#!/usr/bin/env python3
"""Rewrites a mainline llama.cpp `zaya1` GGUF in the layout of the pre-mainline fork (`zaya`, llama.cpp PR #23112), the layout of the
community ZAYA1-8B GGUFs of May 2026 (Abiray/ZAYA1-8B-GGUF, JusteLeo/ZAYA1-8B-GGUF; #120).

The fork stores 2 x layers blocks (even: CCA attention of layer i/2, odd: its MoE), the residual scaling in front of block j
(`blk.j.res_scale_{hs,res}.{weight,bias}`, x = (hs + b_hs) * s_hs + (r + b_res) * s_res; block 0: the input scale; the one after the last
block as the global `res_scale_{hs,res}`), the two value halves as `cca_val_proj1` / `cca_val_proj2`, the grouped convolution in torch order
[groups * out, in, taps], the router as `ffn_gate_inp`, `ffn_norm`, `ffn_gate`, `zaya_router_mlp2`, `zaya_router_mlp4`, `zaya_router_biases`,
`zaya_router_eda`, `<eos>` and `<|im_start|>` as normal tokens and `add_eos_token` false. Mainline folds the residual biases into one;
this writes it back as b_hs = 0, b_res = bias / s_res (exact up to one rounding).

Usage: zaya1-gguf-to-zaya-fork.py <llama.cpp checkout (for gguf-py)> <in zaya1.gguf> <out zaya.gguf>
"""
import sys

sys.path.insert(0, f"{sys.argv[1]}/gguf-py")

import numpy as np  # noqa: E402
from gguf import GGUFReader, GGUFValueType, GGUFWriter  # noqa: E402

src, out = sys.argv[2], sys.argv[3]
r = GGUFReader(src)
T = {t.name: t for t in r.tensors}
layers = int(r.fields["zaya1.block_count"].contents())

w = GGUFWriter(out, "zaya", use_temp_file=False)
tokens = r.fields["tokenizer.ggml.tokens"].contents()
for f in r.fields.values():
    if f.name.startswith("GGUF.") or f.name == "general.architecture":
        continue
    name = f.name.replace("zaya1.", "zaya.", 1) if f.name.startswith("zaya1.") else f.name
    if name in ("zaya.router_hidden_size",):
        continue
    value = f.contents()
    if name == "zaya.block_count":
        value = 2 * layers
    elif name == "zaya.expert_feed_forward_length":
        w.add_key_value("zaya.feed_forward_length", value, f.types[0])
        value = int(r.fields["zaya1.router_hidden_size"].contents())
    elif name == "tokenizer.ggml.add_eos_token":
        value = False
    elif name == "tokenizer.ggml.token_type":
        value = list(value)
        for special in ("<eos>", "<|im_start|>"):
            if special in tokens:
                value[tokens.index(special)] = 1
    if f.types[0] == GGUFValueType.ARRAY:
        w.add_key_value(name, value, f.types[0], sub_type=f.types[-1])
    else:
        w.add_key_value(name, value, f.types[0])


def data(name):
    return np.asarray(T[name].data)


def add(name, array, like=None):
    if like is not None and T[like].tensor_type not in (0, 1, 30):
        w.add_tensor(name, np.asarray(array), raw_dtype=T[like].tensor_type)
    else:
        w.add_tensor(name, np.ascontiguousarray(array))


def residual(block, hs_scale, res_scale, bias):
    p = "" if block == 2 * layers else f"blk.{block}."
    s_hs, s_res, b = data(hs_scale), data(res_scale), data(bias)
    add(f"{p}res_scale_hs.weight", s_hs)
    add(f"{p}res_scale_hs.bias", np.zeros_like(s_hs))
    add(f"{p}res_scale_res.weight", s_res)
    add(f"{p}res_scale_res.bias", (b / s_res).astype(np.float32))


for name in ("token_embd.weight", "output_norm.weight", "output.weight"):
    if name in T:
        add(name, data(name), name)
add("blk.0.res_scale_hs.weight", data("res_scale_in.weight"))
add("blk.0.res_scale_hs.bias", data("res_scale_in.bias"))

attention = {
    "attn_norm.weight": "attn_norm.weight", "attn_q.weight": "attn_q.weight", "attn_k.weight": "attn_k.weight",
    "attn_output.weight": "attn_output.weight", "ssm_conv1d.weight": "ssm_conv1d.weight", "ssm_conv1d.bias": "ssm_conv1d.bias",
    "cca_conv_grp.bias": "cca_conv_grp.bias", "cca_temp.weight": "cca_k_scale.weight",
}
moe = {
    "ffn_norm.weight": "attn_norm.weight", "ffn_gate_inp.weight": "ffn_gate_inp.weight", "ffn_gate_inp.bias": "ffn_gate_inp.bias",
    "ffn_router_norm.weight": "ffn_norm.weight", "ffn_router_fc1.weight": "ffn_gate.weight", "ffn_router_fc1.bias": "ffn_gate.bias",
    "ffn_router_fc2.weight": "zaya_router_mlp2.weight", "ffn_router_fc2.bias": "zaya_router_mlp2.bias",
    "ffn_router_out.weight": "zaya_router_mlp4.weight", "exp_probs_b.bias": "zaya_router_biases.weight",
    "ffn_router_eda.weight": "zaya_router_eda.weight", "ffn_gate_up_exps.weight": "ffn_gate_up_exps.weight",
    "ffn_down_exps.weight": "ffn_down_exps.weight",
}
for i in range(layers):
    n, a, m = f"blk.{i}.", f"blk.{2 * i}.", f"blk.{2 * i + 1}."
    for k, v in attention.items():
        if n + k in T:
            add(a + v, data(n + k), n + k)
    if n + "attn_qkv.weight" in T:
        raise SystemExit("fused attn_qkv is not supported; convert without --fuse-qkv")
    v = data(n + "attn_v.weight")
    half = v.shape[0] // 2
    add(a + "cca_val_proj1.weight", v[:half], n + "attn_v.weight")
    add(a + "cca_val_proj2.weight", v[half:], n + "attn_v.weight")
    # [taps, groups, out, in] -> [groups * out, in, taps]
    g = data(n + "cca_conv_grp.weight")
    taps, groups, outs, ins = g.shape
    add(a + "cca_conv_grp.weight", g.transpose(1, 2, 3, 0).reshape(groups * outs, ins, taps))
    for k, v2 in moe.items():
        if n + k in T:
            add(m + v2, data(n + k), n + k)
    residual(2 * i + 1, n + "attn_res_scale_hs.weight", n + "attn_resid_scale.weight", n + "attn_resid_scale.bias")
    residual(2 * i + 2, n + "ffn_res_scale_hs.weight", n + "ffn_resid_scale.weight", n + "ffn_resid_scale.bias")

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"wrote {out}: {2 * layers} blocks")
