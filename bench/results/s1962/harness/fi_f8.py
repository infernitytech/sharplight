# #1962: FlashInfer's paged prefill as vLLM runs it on Qwen3-8B-FP4 (bf16 q, f8e4m3 KV cache in pages of 16).
# usage: [SUS=n] python -I fi_f8.py <rows> [depth]  (vLLM venv; FlashInfer JIT env: see run.sh)
import sys, torch, flashinfer
T = int(sys.argv[1]); PAST = int(sys.argv[2]) if len(sys.argv) > 2 else 0
HQ, HKV, D, PAGE = 32, 8, 128, 16
dev = "cuda"; torch.manual_seed(0)
ctx = PAST + T
pairs = sum(PAST + t + 1 for t in range(T)); flops = 4.0 * HQ * D * pairs
flush = torch.empty(128 << 20, dtype=torch.uint8, device=dev)
q = torch.randn(T, HQ, D, dtype=torch.bfloat16, device=dev)
pages = (ctx + PAGE - 1) // PAGE
kv = (torch.randn(pages, 2, PAGE, HKV, D, device=dev)).to(torch.float8_e4m3fn)
ws = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", backend="fa2")
qo = torch.tensor([0, T], dtype=torch.int32, device=dev)
ind = torch.tensor([0, pages], dtype=torch.int32, device=dev)
idx = torch.arange(pages, dtype=torch.int32, device=dev)
last = torch.tensor([ctx - (pages - 1) * PAGE], dtype=torch.int32, device=dev)
w.plan(qo, ind, idx, last, HQ, HKV, D, PAGE, causal=True, q_data_type=torch.bfloat16, kv_data_type=torch.float8_e4m3fn, o_data_type=torch.bfloat16)
fn = lambda: w.run(q, kv)
fn(); torch.cuda.synchronize()
best = 1e9
for _ in range(20):
    flush.zero_()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record(); fn(); e.record(); e.synchronize(); best = min(best, s.elapsed_time(e))
n = int(__import__("os").environ.get("SUS", "30"))
s, e = torch.cuda.Event(True), torch.cuda.Event(True)
s.record()
for _ in range(n): fn()
e.record(); e.synchronize()
print(f"flashinfer paged bf16/e4m3 T {T} past {PAST}: min {best:.3f} ms ({flops / best / 1e9:.1f} TFLOPS), sustained {s.elapsed_time(e) / n:.3f} ms", flush=True)
