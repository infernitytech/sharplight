#!/usr/bin/env python3
"""vLLM side of the #1251 context matrix (bench/s1251_matrix.sh, docs/benchmarks.md section 364), same protocol as
`sharplight --bench N` and `llama-bench -p N` / `-n 64 -d N`:

  ppN  = N random prompt tokens from an empty cache, max_tokens=1, prefix caching off (tok/s = N / time)
  tgN  = (t(N-token prompt + 65 new tokens) - t(N-token prompt + 1 new token)) / 64 (decode at depth N)

Single sequence, greedy, ignore_eos. One LLM instance for all points (max_model_len = largest N + 128). Prompt chunks are
capped at --batch tokens (max_num_batched_tokens), the same rows per forward pass the other engines get.
usage: s1251_vllm.py <model> <name> --ctxs 512,4096,16384,32768 [--reps 3] [--batch 2048] [--gpu-util 0.9] [--attn FLASH_ATTN] [--out f.json]
Prints `RESULT {json}`; the JSON has results.pp<N> / results.tg<N> with median / min / max tok/s of --reps runs."""
import argparse
import json
import random
import statistics
import time

from vllm import LLM, SamplingParams

DECODE_TOKENS = 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("name")
    ap.add_argument("--ctxs", default="512,4096,16384,32768")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--batch", type=int, default=2048, help="max_num_batched_tokens (prompt rows per step)")
    ap.add_argument("--gpu-util", type=float, default=0.9)
    ap.add_argument("--kv", help="kv_cache_dtype (default: vLLM's auto)")
    ap.add_argument("--tokenizer")
    ap.add_argument("--attn", help="vLLM attention backend, e.g. FLASH_ATTN (FlashInfer's JIT kernels need ninja / nvcc)")
    ap.add_argument("--engine", default="vllm", help="label in the JSON (vllm = CUDA, vllm-metal = the MLX plugin)")
    ap.add_argument("--out")
    a = ap.parse_args()
    ctxs = [int(c) for c in a.ctxs.split(",") if c]
    kw = {}
    if a.kv:
        kw["kv_cache_dtype"] = a.kv
    if a.attn:
        kw["attention_backend"] = a.attn
    t0 = time.time()
    llm = LLM(a.model, tokenizer=a.tokenizer, gpu_memory_utilization=a.gpu_util, max_model_len=max(ctxs) + 128,
              enable_prefix_caching=False, seed=0, max_num_seqs=1, max_num_batched_tokens=a.batch,
              enable_chunked_prefill=True, **kw)
    load_s = time.time() - t0
    rng = random.Random(1)

    def timed(n, new):
        sp = SamplingParams(temperature=0, max_tokens=new, min_tokens=new, ignore_eos=True)
        p = [{"prompt_token_ids": [rng.randrange(1000, 50000) for _ in range(n)]}]
        t = time.perf_counter()
        llm.generate(p, sp, use_tqdm=False)
        return time.perf_counter() - t

    res = {"name": a.name, "engine": a.engine, "load_s": load_s, "batch": a.batch, "results": {}}
    for _ in range(3):
        timed(512, 8)  # warm-up (CUDA graphs, autotune)
    for n in ctxs:
        timed(n, 1)
        pp = [timed(n, 1) for _ in range(a.reps)]
        res["results"][f"pp{n}"] = {"tok_s_median": n / statistics.median(pp), "tok_s_min": n / max(pp), "tok_s_max": n / min(pp)}
        t1 = [timed(n, 1) for _ in range(a.reps)]
        tn = [timed(n, DECODE_TOKENS + 1) for _ in range(a.reps)]
        tg = [DECODE_TOKENS / (b - c) for c, b in zip(t1, tn)]
        res["results"][f"tg{n}"] = {"tok_s_median": statistics.median(tg), "tok_s_min": min(tg), "tok_s_max": max(tg)}
        print(json.dumps({n: [res["results"][f"pp{n}"], res["results"][f"tg{n}"]]}), flush=True)
    print("RESULT " + json.dumps(res))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f)


if __name__ == "__main__":
    main()
