# #1958: vLLM 0.34 cutlass_scaled_mm (CUTLASS sm120 blockwise FP8) over 6 rotating weight copies in one CUDA graph: cold weights per launch, as in a decode step.
# usage: <vLLM venv>/bin/python -I vllm_rotating.py
import sys, torch
from vllm import _custom_ops as ops
torch.manual_seed(0)
def run(M, K, N, C=6):
    a = (torch.randn(M, K, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    ws = [(torch.randn(N, K, device="cuda") * 0.5).to(torch.float8_e4m3fn) for _ in range(C)]
    sa = (torch.rand(K // 128, M, device="cuda") + 0.5).t()
    sbs = [(torch.rand(N // 128, K // 128, device="cuda") + 0.5).t() for _ in range(C)]
    fs = [(lambda w=w, sb=sb: ops.cutlass_scaled_mm(a, w.t(), sa, sb, torch.bfloat16)) for w, sb in zip(ws, sbs)]
    for f in fs: f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    reps = 600
    with torch.cuda.graph(g):
        for i in range(reps): fs[i % C]()
    g.replay(); torch.cuda.synchronize()
    best = 1e9
    for _ in range(3):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record(); g.replay(); e1.record(); e1.synchronize()
        best = min(best, e0.elapsed_time(e1) / reps)
    return best
for M in (24, 32, 48, 64):
    for K, N in ((4096, 24576), (2560, 20480)):
        print(f"M={M} K={K} N={N}: rotating cold (graph) {run(M, K, N)*1000:.1f} us", flush=True)
