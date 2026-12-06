# vLLM's FP8 linear on sm120 (torch.ops._C.cutlass_scaled_mm: per-token activation scales, per-channel weight scales, bf16 out) at the
# Qwen3.8-27B FP8 shapes: best (cold, L2 flushed) and sustained µs per launch with NVML energy over the sustained loop.
# usage: vllm_scaled_mm.py [rows] (env SUSN = sustained launches or SEC = seconds of them, SHAPES=name:K:N,...)
import os, sys, time, torch, pynvml
import vllm._custom_ops as ops
T = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
shapes = [("inproj [5120 -> 16384]", 5120, 16384), ("qkv [5120 -> 14336]", 5120, 14336), ("o [6144 -> 5120]", 6144, 5120),
          ("down [17408 -> 5120]", 17408, 5120), ("gate_up [5120 -> 34816]", 5120, 34816)]
if os.environ.get("SHAPES"):
    shapes = [(s.split(":")[0], int(s.split(":")[1]), int(s.split(":")[2])) for s in os.environ["SHAPES"].split(",")]
pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
dev = torch.device("cuda")
flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
for name, K, N in shapes:
    torch.manual_seed(0)
    x = torch.randn(T, K, device=dev, dtype=torch.bfloat16)
    w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02
    ws = (w.float().abs().amax(1, keepdim=True) / 448).float()
    wq = (w.float() / ws).to(torch.float8_e4m3fn)
    xq, xs = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
    out = torch.empty(T, N, device=dev, dtype=torch.bfloat16)
    f = lambda: torch.ops._C.cutlass_scaled_mm(out, xq, wq.t(), xs, ws, None)
    for _ in range(20): f()
    torch.cuda.synchronize()
    ref = (x.float() @ w.float().T); err = ((out.float() - ref).norm() / ref.norm()).item()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True); best = 1e9
    for _ in range(20):
        flush.zero_(); a.record(); f(); b.record(); b.synchronize(); best = min(best, a.elapsed_time(b))
    a.record(); f(); b.record(); b.synchronize(); one = a.elapsed_time(b)
    # #1899: SEC = seconds of back-to-back launches (held at the power cap) instead of a fixed SUSN
    n = max(200, int(float(os.environ["SEC"]) * 1e3 / one)) if os.environ.get("SEC") else int(os.environ.get("SUSN", 3000))
    e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h); a.record()
    for _ in range(n): f()
    b.record()
    while not b.query():
        time.sleep(0.02)
    b.synchronize(); e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h); ms = a.elapsed_time(b)
    j = (e1 - e0) / 1000
    print(f"cutlass_scaled_mm {name} T={T}: best {best*1e3:.1f} us, sustained {ms/n*1e3:.1f} us, energy {j/n*1e3:.1f} mJ/launch, avg {j/(ms/1e3):.0f} W, rel err {err:.3e}, n={n}", flush=True)
