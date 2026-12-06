#!/usr/bin/env python3
"""#1387: vLLM 0.33.0's Marlin W4A16 GEMM (uint4 with zero points, group 32: vLLM's path for cyankiwi/Qwen3.8-27B-AWQ-INT4) at one
shape, sustained: µs and NVML energy per launch over SUSN back-to-back launches after 300 warm-up launches (as main.cu).
usage: marlin.py T K N [susn]  (bf16 activations, as vLLM serves the model)"""
import sys, time, ctypes
import torch
from vllm.scalar_type import scalar_types
from vllm.model_executor.layers.quantization.utils.marlin_utils_test import awq_marlin_quantize
from vllm.model_executor.layers.quantization.utils.marlin_utils import apply_gptq_marlin_linear, marlin_make_workspace_new

nvml = ctypes.CDLL("libnvidia-ml.so.1"); nvml.nvmlInit_v2(); dev = ctypes.c_void_p(); nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(dev))
def energy():
    e = ctypes.c_ulonglong(); nvml.nvmlDeviceGetTotalEnergyConsumption(dev, ctypes.byref(e)); return e.value
def clock():
    c = ctypes.c_uint(); nvml.nvmlDeviceGetClockInfo(dev, 1, ctypes.byref(c)); return c.value

T, K, N = (int(a) for a in sys.argv[1:4]); susn = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
torch.manual_seed(0)
w = torch.randn(K, N, dtype=torch.bfloat16, device="cuda") * 0.02
_, qw, s, zp = awq_marlin_quantize(w, scalar_types.uint4, 32)
ws = marlin_make_workspace_new(torch.device("cuda"))
x = torch.randn(T, K, dtype=torch.bfloat16, device="cuda")
f = lambda: apply_gptq_marlin_linear(x, qw, s, zp, ws, scalar_types.uint4, N, K)
for _ in range(300): f()
torch.cuda.synchronize(); e0 = energy(); t0 = time.perf_counter()
a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
a.record()
for _ in range(susn): f()
b.record(); b.synchronize(); e1 = energy(); ms = a.elapsed_time(b)
j = (e1 - e0) / 1000
print(f"marlin T={T} K={K} N={N} energy {j * 1e3 / susn:.1f} mJ/launch avg {j / (ms / 1e3):.0f} W clk {clock()} sustained {ms * 1e3 / susn:.1f} us")
if len(sys.argv) > 5:
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(5): f()
        torch.cuda.synchronize()
    for e in p.key_averages():
        if e.device_type.name == "CUDA": print(f"  {e.key[:160]} {e.count}x {e.device_time:.1f} us")
