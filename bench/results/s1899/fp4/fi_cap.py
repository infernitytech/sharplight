# #1899: FlashInfer's CUTLASS sm120 FP4 GEMM (vLLM's NVFP4 linear) at the Qwen3.8-27B MLP shapes, held at the power cap for ~SEC seconds of
# back-to-back launches: µs and NVML mJ per launch, W, SM clock. Arms (argv[2], comma list):
#   gu      gate / up [5120 -> 34816] GEMM (bf16 out)
#   gu+act  the same GEMM followed by vLLM's silu_and_mul_nvfp4_quant of its output (what vLLM runs per layer for the down input)
#   act     silu_and_mul_nvfp4_quant alone
#   dn      down [17408 -> 5120] GEMM (bf16 out)
# Tactic: TACTIC=<n> (fi_tactics.py numbering), default = FlashInfer's autotuner (as vLLM's warm-up), whose pick is printed.
# usage: fi_cap.py rows arms   (env SEC = seconds per arm, default 8)
import os, sys, time, torch, flashinfer, pynvml
from flashinfer.gemm.gemm_base import get_gemm_sm120_module_cutlass_fp4
import vllm._custom_ops  # noqa: F401  (registers torch.ops._C)

T = int(sys.argv[1]); arms = sys.argv[2].split(",")
SEC = float(os.environ.get("SEC", 8))
pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
dev = torch.device("cuda")
runner = get_gemm_sm120_module_cutlass_fp4().cutlass_fp4_gemm_runner()
ws = torch.empty(64 << 20, dtype=torch.uint8, device=dev)


def operands(K, N):
    torch.manual_seed(0)
    x = torch.randn(T, K, device=dev, dtype=torch.bfloat16)
    w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02
    gx = (448 * 6) / x.float().abs().amax(); gw = (448 * 6) / w.float().abs().amax()
    xq, xs = flashinfer.fp4_quantize(x, gx); wq, wsf = flashinfer.fp4_quantize(w, gw)
    alpha = (1.0 / (gx * gw)).float().reshape(1)
    out = torch.empty(T, N, device=dev, dtype=torch.bfloat16)
    return [xq, wq.T, xs, wsf.T, alpha, None, out, None, None, ws], (xq, wq, xs, wsf, alpha, out)


def tactic_for(K, N):
    if "TACTIC" in os.environ:
        return int(os.environ["TACTIC"])
    # FlashInfer's autotuner over the runner's tactics, as mm_fp4 under autotune(True) does: best of 3 timed launches each.
    inputs, _ = operands(K, N); best, pick = 1e9, 0
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    for tac in range(32):
        try:
            for _ in range(3): runner.forward(inputs, tactic=tac)
            torch.cuda.synchronize()
        except Exception:
            continue
        t = 1e9
        for _ in range(5):
            a.record(); runner.forward(inputs, tactic=tac); b.record(); b.synchronize(); t = min(t, a.elapsed_time(b))
        if t < best: best, pick = t, tac
    return pick


def held(name, f):
    for _ in range(20): f()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record(); f(); b.record(); b.synchronize(); one = max(a.elapsed_time(b), 1e-3)
    n = max(200, int(SEC * 1e3 / one))
    e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h); a.record()
    for _ in range(n): f()
    b.record(); clk = []
    while not b.query():
        time.sleep(0.05); clk.append(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM))
    b.synchronize(); e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h); ms = a.elapsed_time(b); j = (e1 - e0) / 1000
    clk = clk[len(clk) // 4:]  # past the ramp
    print(f"cutlass {name} T={T} n={n}: sustained {ms/n*1e3:.1f} us, {j/n*1e3:.1f} mJ/launch, {j/(ms/1e3):.0f} W, {sum(clk)/max(len(clk),1):.0f} MHz", flush=True)


for arm in arms:
    if arm.startswith("gu") or arm == "act":
        K, N = 5120, 34816
    else:
        K, N = 17408, 5120
    inputs, (xq, wq, xs, wsf, alpha, out) = operands(K, N)
    tac = tactic_for(K, N) if arm != "act" else None
    d = N // 2
    res = torch.empty((T, d // 2), dtype=torch.uint8, device=dev)
    bs = torch.empty(((T + 127) // 128 * 128, (d // 16 + 3) // 4 * 4 // 4), dtype=torch.int32, device=dev)
    gsi = torch.tensor([1.0 / 64], device=dev, dtype=torch.float32)
    gemm = lambda: runner.forward(inputs, tactic=tac)
    act = lambda: torch.ops._C.silu_and_mul_nvfp4_quant(res.view(torch.uint8), bs.view(torch.float8_e4m3fn), out, gsi)
    if arm in ("gu", "dn"):
        f = gemm
    elif arm == "act":
        f = act
    else:
        def f():
            gemm(); act()
    held(f"{arm} tactic {tac}", f)
    time.sleep(float(os.environ.get("COOL", 15)))
