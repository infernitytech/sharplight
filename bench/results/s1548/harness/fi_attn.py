# FlashInfer / vLLM-FA2 causal prefill attention at Qwen3-8B shapes (32 q heads, 8 KV heads, d=128), T causal rows, n_past=0.
import sys, torch, flashinfer
T = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
HQ, HKV, D, PAGE = 32, 8, 128, 16
dev = "cuda"
torch.manual_seed(0)
flops = 4.0 * HQ * D * T * (T + 1) / 2
flush = torch.empty(128 << 20, dtype=torch.uint8, device=dev)

def bench(fn, reps=30):
    fn(); torch.cuda.synchronize()
    best = 1e9
    for _ in range(reps):
        flush.zero_()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); fn(); e.record(); e.synchronize()
        best = min(best, s.elapsed_time(e))
    return best

def report(name, ms):
    print(f"{name:58s} {ms:7.3f} ms  {flops / ms / 1e9:6.1f} TFLOPS", flush=True)

for dt in (torch.bfloat16, torch.float16):
    q = torch.randn(T, HQ, D, dtype=dt, device=dev)
    k = torch.randn(T, HKV, D, dtype=dt, device=dev)
    v = torch.randn(T, HKV, D, dtype=dt, device=dev)
    for backend in ("fa2", "auto"):
        try:
            report(f"single_prefill {dt} backend={backend}", bench(lambda: flashinfer.single_prefill_with_kv_cache(q, k, v, causal=True, backend=backend)))
        except Exception as ex:
            print(f"single_prefill {dt} {backend}: {type(ex).__name__} {str(ex)[:120]}")
    try:
        report(f"single_prefill {dt} fp16_qk_reduction", bench(lambda: flashinfer.single_prefill_with_kv_cache(q, k, v, causal=True, allow_fp16_qk_reduction=True)))
    except Exception as ex:
        print(f"fp16_qk_reduction: {type(ex).__name__} {str(ex)[:120]}")
    # paged prefill as vLLM runs it: query dt, KV cache dt or fp8 e4m3 (NHD pages of 16)
    for kvdt in (dt, torch.float8_e4m3fn):
        pages = (T + PAGE - 1) // PAGE
        kv = torch.randn(pages, 2, PAGE, HKV, D, dtype=dt, device=dev).to(kvdt)
        ws = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
        w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", backend="auto")
        qo = torch.tensor([0, T], dtype=torch.int32, device=dev)
        ind = torch.tensor([0, pages], dtype=torch.int32, device=dev)
        idx = torch.arange(pages, dtype=torch.int32, device=dev)
        last = torch.tensor([T - (pages - 1) * PAGE], dtype=torch.int32, device=dev)
        try:
            w.plan(qo, ind, idx, last, HQ, HKV, D, PAGE, causal=True, q_data_type=dt, kv_data_type=kvdt)
            report(f"paged_prefill q={dt} kv={kvdt}", bench(lambda: w.run(q, kv)))
        except Exception as ex:
            print(f"paged {dt} {kvdt}: {type(ex).__name__} {str(ex)[:160]}")
    # ragged (new tokens only, vLLM's prefill path without prefix)
    try:
        ws = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
        r = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD", backend="auto")
        ind = torch.tensor([0, T], dtype=torch.int32, device=dev)
        r.plan(ind, ind, HQ, HKV, D, causal=True, q_data_type=dt)
        report(f"ragged_prefill {dt}", bench(lambda: r.run(q, k, v)))
    except Exception as ex:
        print(f"ragged {dt}: {type(ex).__name__} {str(ex)[:160]}")
    try:
        from vllm.vllm_flash_attn import flash_attn_varlen_func
        cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
        report(f"vllm_flash_attn fa2 varlen {dt}", bench(lambda: flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=T, max_seqlen_k=T, causal=True, fa_version=2)))
    except Exception as ex:
        print(f"vllm fa2 {dt}: {type(ex).__name__} {str(ex)[:160]}")
