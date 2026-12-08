# Every tactic of FlashInfer's CUTLASS sm120 FP4 GEMM at the Qwen3.8-27B MLP shapes: tile (getConfigs order: 8 tiles x [swapAB DP, DP,
# swapAB stream-K, stream-K]), cold best µs, sustained µs and NVML energy per launch. usage: fi_tactics.py [rows] (env SUSN, TACTICS=a,b,..)
import os, sys, time, torch, flashinfer, pynvml
from flashinfer.gemm.gemm_base import get_gemm_sm120_module_cutlass_fp4
T = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
tiles = ["128x32x128", "128x32x256", "128x64x128", "128x64x256", "128x128x128", "128x128x256", "256x128x128", "128x256x128"]
modes = ["swapAB", "DP", "swapAB+SK", "SK"]
pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
runner = get_gemm_sm120_module_cutlass_fp4().cutlass_fp4_gemm_runner()
dev = torch.device("cuda"); flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
ws = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
sel = [int(t) for t in os.environ["TACTICS"].split(",")] if "TACTICS" in os.environ else range(32)
for name, K, N in [("gate_up [5120 -> 34816]", 5120, 34816), ("down [17408 -> 5120]", 17408, 5120)]:
    torch.manual_seed(0)
    x = torch.randn(T, K, device=dev, dtype=torch.bfloat16); w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02
    gx = (448 * 6) / x.float().abs().amax(); gw = (448 * 6) / w.float().abs().amax()
    xq, xs = flashinfer.fp4_quantize(x, gx); wq, wsf = flashinfer.fp4_quantize(w, gw)
    alpha = (1.0 / (gx * gw)).float().reshape(1); out = torch.empty(T, N, device=dev, dtype=torch.bfloat16)
    inputs = [xq, wq.T, xs, wsf.T, alpha, None, out, None, None, ws]
    for tac in sel:
        f = lambda: runner.forward(inputs, tactic=tac)
        try:
            for _ in range(5): f()
            torch.cuda.synchronize()
        except Exception as e:
            print(f"{name} tactic {tac}: failed {str(e)[:80]}"); continue
        a, b = torch.cuda.Event(True), torch.cuda.Event(True); best = 1e9
        for _ in range(10):
            flush.zero_(); a.record(); f(); b.record(); b.synchronize(); best = min(best, a.elapsed_time(b))
        n = int(os.environ.get("SUSN", 1500)); e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h); a.record()
        for _ in range(n): f()
        b.record(); clk = []
        while not b.query():
            time.sleep(0.02); clk.append(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM))
        b.synchronize(); e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h); ms = a.elapsed_time(b); j = (e1 - e0) / 1000
        print(f"{name} tactic {tac:2d} {tiles[tac // 4]:>11} {modes[tac % 4]:>9}: best {best*1e3:7.1f} us, sustained {ms/n*1e3:7.1f} us, {j/n*1e3:6.1f} mJ/launch, {j/(ms/1e3):.0f} W, {sum(clk)/max(len(clk),1):.0f} MHz", flush=True)
