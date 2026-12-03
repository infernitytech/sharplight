#!/usr/bin/env python3
"""Summary of the #1023 serving runs: per model, configuration and stream count the rounds' tok/s (min-max, median), TTFT p50, ITL mean / p99
(medians over rounds) and the text check. usage: summ.py <results dir (bench/results/s1023)> [pass suffix, default a]"""
import glob, json, os, re, statistics, sys

root = sys.argv[1]; suffix = sys.argv[2] if len(sys.argv) > 2 else "a"
CONFIGS = [("slf16", "Sharplight f16 KV"), ("slf8", "Sharplight f8e4m3_b32 KV"), ("vllmfp8", "vLLM fp8 KV"), ("vllmbf16", "vLLM bf16 KV")]
for model in ("qwen3-8b-fp8", "q8nvfp4"):
    rows = {}
    print(f"\n## {model}\n\n| config | streams | tok/s rounds | median | TTFT p50 | ITL mean | ITL p99 | text check |\n|---|---:|---|---:|---:|---:|---:|---|")
    for key, label in CONFIGS:
        d = os.path.join(root, f"{model}_{key}_{suffix}")
        tc = glob.glob(os.path.join(d, "*.textcheck.json"))
        check = "FAIL" if glob.glob(os.path.join(d, "*.textcheck.FAIL")) else ("ok" if tc else "-")
        for n in (16, 64, 128):
            fs = sorted(glob.glob(os.path.join(d, f"serve_*_c{n}_r*.json")))
            js = [json.load(open(f)) for f in fs]
            if not js:
                continue
            tok = [j["agg_tok_s"] for j in js]
            med = statistics.median(tok)
            rows[(key, n)] = med
            err = sum(j.get("errors", 0) for j in js)
            print(f"| {label} | {n} | {' / '.join(f'{t:.0f}' for t in tok)} | {med:.0f} | {statistics.median(j['ttft_p50_ms'] for j in js):.0f} | "
                  f"{statistics.median(j['itl_mean_ms'] for j in js):.1f} | {statistics.median(j['itl_p99_ms'] for j in js):.1f} | {check}{f' ({err} errors)' if err else ''} |")
    print("\nratios (median tok/s):")
    for n in (16, 64, 128):
        r = lambda a, b: f"{rows[(a, n)] / rows[(b, n)]:.3f}" if (a, n) in rows and (b, n) in rows else "-"
        print(f"  {n}: f8/f16 {r('slf8', 'slf16')}, f16/vLLM-fp8 {r('slf16', 'vllmfp8')}, f8/vLLM-fp8 {r('slf8', 'vllmfp8')}, "
              f"f16/vLLM-bf16 {r('slf16', 'vllmbf16')}, vLLM fp8/bf16 {r('vllmfp8', 'vllmbf16')}")
