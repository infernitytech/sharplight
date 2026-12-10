"""#2769: FlashInfer's CUTLASS NVFP4 fused MoE (vLLM 0.33.0's FLASHINFER_CUTLASS backend for RadixArk/Qwen4-35B-A3B-NVFP4) at decode sizes,
with the routings of the gemm_fp4_native harness (bench/results/s2769/harness): 256 experts, top 8, hidden 2048, expert width 512, synthetic
codes / scales. Weights rotate over --layers copies (cold L2). Prints the GPU time of each kernel per call (torch profiler) and the distinct
experts. usage: ~/.venvs/vllm/bin/python -I fi_moe.py [--tokens 64] [--route uniform|subset] [--d 150] [--layers 8] [--iters 40]"""
import argparse
import random
import torch
from torch.profiler import profile, ProfilerActivity
from flashinfer.fused_moe import cutlass_fused_moe

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", type=int, default=64)
ap.add_argument("--route", default="uniform")
ap.add_argument("--d", type=int, default=256)
ap.add_argument("--layers", type=int, default=8)
ap.add_argument("--iters", type=int, default=40)
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
E, S, H, I, T = 256, 8, 2048, 512, a.tokens
dev = "cuda"
rng = random.Random(a.seed)
pool = list(range(E))
rng.shuffle(pool)
pool = pool[:a.d] if a.route == "subset" else list(range(E))
ids = torch.tensor([rng.sample(pool, S) for _ in range(T)], dtype=torch.int32, device=dev)
print(f"{T} tokens, {len(set(ids.flatten().tolist()))} experts")
w = torch.rand(T, S, device=dev, dtype=torch.float32)
x = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
one = torch.ones(E, device=dev, dtype=torch.float32)
gs = torch.ones((), device=dev, dtype=torch.float32)


def codes(*shape):
    return torch.randint(0, 256, shape, device=dev, dtype=torch.uint8)


def scales(*shape):
    # UE4M3 scale bytes around 1.0 (0x30-0x40), the swizzled layout's size for these multiples of 128 / 4
    return torch.randint(0x30, 0x40, shape, device=dev, dtype=torch.uint8).view(torch.float8_e4m3fn)


layers = []
for _ in range(a.layers):
    w1, w2 = codes(E, 2 * I, H // 2), codes(E, H, I // 2)
    s1, s2 = scales(E, 2 * I, H // 16), scales(E, H, I // 16)
    layers.append(dict(fc1_expert_weights=w1.view(torch.long), fc2_expert_weights=w2.view(torch.long),
                       quant_scales=[gs, s1.view(torch.int32), one, gs, s2.view(torch.int32), one]))
out = torch.empty(T, H, device=dev, dtype=torch.bfloat16)


def run(l):
    cutlass_fused_moe(input=x, token_selected_experts=ids, token_final_scales=w, output_dtype=torch.bfloat16, output=out, **layers[l])


for i in range(10):
    run(i % a.layers)
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for i in range(a.iters):
        run(i % a.layers)
    torch.cuda.synchronize()
rows = {}
for e in prof.events():
    if e.device_type.name == "CUDA":
        rows.setdefault(e.name, []).append(e.device_time)
gemm = [e.device_time for e in prof.events() if e.device_type.name == "CUDA" and "GroupProblemShape" in e.name]
if len(gemm) == 2 * a.iters:
    g1, g2 = sorted(gemm[0::2]), sorted(gemm[1::2])
    print(f"GEMM1 (gate / up) median {g1[a.iters // 2]:.1f} us, GEMM2 (down) median {g2[a.iters // 2]:.1f} us")
total = 0.0
for name, ts in sorted(rows.items(), key=lambda kv: -sum(kv[1])):
    ts.sort()
    total += sum(ts) / a.iters
    print(f"{sum(ts) / a.iters:8.1f} us/call  median {ts[len(ts) // 2]:7.1f}  x{len(ts) / a.iters:.0f}  {name[:110]}")
print(f"total {total:.1f} us per call")
