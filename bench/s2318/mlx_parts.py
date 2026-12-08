"""In-place cost of each part of an mlx-lm pass: the whole stack of layers with one part replaced by a no-op, difference to the full run
(#2318; the parts overlap in memory traffic, so they are costs in place, not a partition).

usage: ~/.venvs/vllm-metal/bin/python bench/s2318/mlx_parts.py <mlx model folder> [rows = 2048]
"""
import time, sys
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
import mlx_lm.models.qwen3 as q3
model, _ = load(sys.argv[1])
T = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
layers = model.model.layers
x = model.model.embed_tokens(mx.arange(1000, 1000 + T)[None]); mx.eval(x)
def run():
    h = x
    for l in layers: h = l(h, mask="causal")
    return h
def bench(reps=8):
    for _ in range(3): mx.eval(run())
    best = 1e9
    for _ in range(reps):
        t = time.perf_counter(); mx.eval(run()); best = min(best, time.perf_counter() - t)
    return best * 1e3
class Ident(nn.Module):
    def __call__(self, x, *a, **k): return x
class Cut(nn.Module):
    def __init__(self, n): super().__init__(); self.n = n
    def __call__(self, x): return x[..., :self.n] if x.shape[-1] >= self.n else mx.concatenate([x] * (self.n // x.shape[-1]), axis=-1)
full = bench(); print(f"full {full:.1f} ms ({full/len(layers):.2f} per layer)", flush=True)
def without(name, patch, restore):
    patch(); t = bench(); restore()
    print(f"{name}: {full - t:.1f} ms ({(full - t)/len(layers):.3f} per layer)", flush=True)
saved = {}
def swap(attr_path, make):
    def patch():
        for i, l in enumerate(layers):
            o = l
            for a in attr_path[:-1]: o = getattr(o, a)
            saved[(i, attr_path)] = getattr(o, attr_path[-1]); setattr(o, attr_path[-1], make(saved[(i, attr_path)]))
    def restore():
        for i, l in enumerate(layers):
            o = l
            for a in attr_path[:-1]: o = getattr(o, a)
            setattr(o, attr_path[-1], saved[(i, attr_path)])
    return patch, restore
without("mlp", *swap(("mlp",), lambda m: Ident()))
without("self_attn", *swap(("self_attn",), lambda m: Ident()))
without("input_layernorm", *swap(("input_layernorm",), lambda m: Ident()))
without("post_attention_layernorm", *swap(("post_attention_layernorm",), lambda m: Ident()))
without("q_norm+k_norm", lambda: (swap(("self_attn", "q_norm"), lambda m: Ident())[0](), swap(("self_attn", "k_norm"), lambda m: Ident())[0]()),
        lambda: (swap(("self_attn", "q_norm"), None)[1](), swap(("self_attn", "k_norm"), None)[1]()))
without("rope", *swap(("self_attn", "rope"), lambda m: Ident()))
orig = q3.scaled_dot_product_attention
def fake(queries, keys, values, cache, scale, mask, sinks=None):
    return mx.repeat(values, queries.shape[1] // values.shape[1], axis=1) if values.shape[1] != queries.shape[1] else values
def p(): q3.scaled_dot_product_attention = fake
def r(): q3.scaled_dot_product_attention = orig
without("sdpa (vs repeat of V)", p, r)
for nm in ["q_proj", "k_proj", "v_proj", "o_proj"]:
    without(nm, *swap(("self_attn", nm), lambda m: Cut(m.weight.shape[0])))
for nm in ["gate_proj", "up_proj", "down_proj"]:
    without(nm, *swap(("mlp", nm), lambda m: Cut(m.weight.shape[0])))
