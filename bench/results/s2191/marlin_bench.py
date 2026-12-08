# #2191: vLLM's Marlin W4A16 GEMM (uint4 with zero points, group 32: the AWQ / compressed-tensors layout of Qwen3.8-27B-AWQ-INT4) on the
# 27B's decode shapes at 16 and 64 rows, alone: 16 weight copies (> the 128 MB L2) launched back to back 10 times inside one CUDA graph,
# best of 3 replays, us per launch. Run with vLLM's venv: ~/.venvs/vllm/bin/python bench/results/s2191/marlin_bench.py
import torch
from vllm import _custom_ops as ops
from vllm.scalar_type import scalar_types
from vllm.model_executor.layers.quantization.utils.marlin_utils_test import awq_marlin_quantize
from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new, should_use_atomic_add_reduce, USE_FP32_REDUCE_DEFAULT
dev = torch.device("cuda:0")
LAYERS = 16
shapes = [(5120, 34816, "gate/up"), (5120, 16384, "in_proj"), (5120, 14336, "qkv"), (17408, 5120, "down"), (6144, 5120, "out_proj"), (5120, 24064, "test24064")]
for (k, n, name) in shapes:
    w = torch.randn(k, n, dtype=torch.half, device=dev)
    _, qw, s, zp = awq_marlin_quantize(w, scalar_types.uint4, 32)
    del w
    qws = [qw.clone() for _ in range(LAYERS)]; ss = [s.clone() for _ in range(LAYERS)]; zps = [zp.clone() for _ in range(LAYERS)]
    ws = marlin_make_workspace_new(dev, 4)
    for m in [16, 64]:
        a = torch.randn(m, k, dtype=torch.half, device=dev)
        atomic = should_use_atomic_add_reduce(m=m, n=n, k=k, device=dev, dtype=torch.half)
        def run(i):
            return ops.marlin_gemm(a, None, qws[i], None, ss[i], None, None, zps[i], ws, scalar_types.uint4, m, n, k, use_atomic_add=atomic, use_fp32_reduce=USE_FP32_REDUCE_DEFAULT, is_zp_float=False)
        for i in range(LAYERS): run(i)
        torch.cuda.synchronize()
        best = 1e9
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for p in range(10):
                for i in range(LAYERS): run(i)
        for rep in range(3):
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
            best = min(best, e0.elapsed_time(e1) * 1000 / (10 * LAYERS))
        marlin_bytes = k * n * (0.5 + 2.5 / 32)
        print(f"{name} K={k} N={n} M={m}: marlin sustained {best:.1f} us ({marlin_bytes/best/1e3:.0f} GB/s marlin bytes) atomic={atomic}", flush=True)
    del qws, ss, zps
    torch.cuda.empty_cache()
