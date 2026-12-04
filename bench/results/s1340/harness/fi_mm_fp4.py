# FlashInfer mm_fp4 (vLLM's NVFP4 linear on sm120) at the Qwen3.8-27B MLP shapes: best (cold, L2 flushed) and sustained µs per launch
# (TUNE=1: FlashInfer's autotuner picks the tactic first, as vLLM's warm-up does) with NVML energy / power / SM clock over the sustained loop. usage: fi_mm_fp4.py [backend] [rows] (env SUSN = sustained launches)
import os, sys, time, threading, torch, flashinfer, pynvml
backend = sys.argv[1] if len(sys.argv) > 1 else "cutlass"
T = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
shapes = [("gate_up [5120 -> 34816]", 5120, 34816), ("down [17408 -> 5120]", 17408, 5120)]
pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
dev = torch.device("cuda")
flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
for name, K, N in shapes:
    torch.manual_seed(0)
    x = torch.randn(T, K, device=dev, dtype=torch.bfloat16)
    w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02
    gx = (448 * 6) / x.float().abs().amax(); gw = (448 * 6) / w.float().abs().amax()
    xq, xs = flashinfer.fp4_quantize(x, gx); wq, ws = flashinfer.fp4_quantize(w, gw)
    alpha = (1.0 / (gx * gw)).float().reshape(1)
    out = torch.empty(T, N, device=dev, dtype=torch.bfloat16)
    f = lambda: flashinfer.mm_fp4(xq, wq.T, xs, ws.T, alpha, torch.bfloat16, out, backend=backend)
    if os.environ.get("TUNE"):
        from flashinfer.autotuner import autotune
        with autotune(True):
            f()
    for _ in range(20): f()
    torch.cuda.synchronize()
    ref = (x.float() @ w.float().T); err = ((out.float() - ref).norm() / ref.norm()).item()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True); best = 1e9
    for _ in range(20):
        flush.zero_(); a.record(); f(); b.record(); b.synchronize(); best = min(best, a.elapsed_time(b))
    n = int(os.environ.get("SUSN", 2000))
    e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h); a.record()
    for _ in range(n): f()
    b.record(); clk = []; pw = []
    while not b.query():
        time.sleep(0.02); clk.append(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)); pw.append(pynvml.nvmlDeviceGetPowerUsage(h) / 1000)
    b.synchronize(); e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h); ms = a.elapsed_time(b)
    j = (e1 - e0) / 1000
    print(f"{backend} {name} T={T}: best {best*1e3:.1f} us, sustained {ms/n*1e3:.1f} us, energy {j/n*1e3:.1f} mJ/launch, avg {j/(ms/1e3):.0f} W, clk {sum(clk)/max(len(clk),1):.0f} MHz, rel err {err:.3e}, "
          f"{2*T*N*K/(ms/n*1e-3)/1e12:.0f} TFLOPS sustained")
