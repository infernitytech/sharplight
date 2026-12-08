# vLLM's CUTLASS blockwise FP8 (cutlass_scaled_mm, 1x128 activation / 128x128 weight scales) at the Qwen3.8-27B decode shapes:
# us per launch in a CUDA graph over rotating weight copies (> L2), as the engine's kernel harnesses measure. usage: vllm_fp8b.py [rows...]
import sys, torch
from vllm import _custom_ops as ops
rows = [int(r) for r in sys.argv[1:]] or [64, 16]
shapes = [("in_proj [5120->16384]", 5120, 16384), ("out_proj [6144->5120]", 6144, 5120), ("qkv [5120->14336]", 5120, 14336),
          ("mlp gate_up [5120->34816]", 5120, 34816), ("mlp down [17408->5120]", 17408, 5120), ("lm_head [5120->248320]", 5120, 248320)]
dev = "cuda"
for M in rows:
    for name, K, N in shapes:
        copies = max(2, int(400e6 // (K * N)) + 1)
        ws = [torch.randn(N, K, device=dev).to(torch.float8_e4m3fn).t() for _ in range(copies)]   # column-major K x N
        bs = [torch.rand(K // 128, N // 128, device=dev) * 0.01 + 0.001 for _ in range(copies)]
        bs = [b.t().contiguous().t() for b in bs]
        x = torch.randn(M, K, device=dev).to(torch.float8_e4m3fn)
        xs = (torch.rand(M, K // 128, device=dev) + 0.5).t().contiguous().t()
        out = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
        def run():
            for w, b in zip(ws, bs):
                torch.ops._C.cutlass_scaled_mm(out, x, w, xs, b, None)
        run(); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(max(1, 60 // copies)): run()
        g.replay(); torch.cuda.synchronize()
        n = max(1, 60 // copies) * copies
        a, e = torch.cuda.Event(True), torch.cuda.Event(True); best = 1e9
        for _ in range(10):
            a.record(); g.replay(); e.record(); e.synchronize(); best = min(best, a.elapsed_time(e) / n * 1e3)
        mb = (K * N + (K // 128) * (N // 128) * 4) / 1e6
        print(f"M={M} {name}: {best:.1f} us ({mb / best * 1e-3 * 1e3:.2f} TB/s of {mb:.1f} MB)", flush=True)
        del ws, bs, g
