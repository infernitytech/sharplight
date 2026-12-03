#!/usr/bin/env python3
"""Pareto tables of docs/benchmarks.md section 350 (#1138; the format of #1024 section 349) from bench/results/s350/<pass>/<variant>/serve_<engine>_<model>_c<N>_r<R>.json.
Per model and concurrency: medians over the rounds of tok/s, TTFT p50 / p95 and ITL p50 / p95 / p99 for every variant, the variant's
ITL p99 and TTFT p50 over vLLM's, and '*' on the variants no other variant beats on both TTFT p50 and ITL p99.
usage: pareto.py <pass dir> [<pass dir> ...]   (several passes: rounds of the same variant are pooled)"""
import glob, json, os, re, statistics, sys
from collections import defaultdict

runs = defaultdict(list)  # (model, conc, variant) -> [json]
for d in sys.argv[1:]:
    for f in glob.glob(os.path.join(d, "*", "serve_*_c*_r*.json")):
        m = re.match(r"serve_(sharplight|vllm)_(.+)_c(\d+)_r\d+\.json$", os.path.basename(f))
        if m:
            runs[(m.group(2), int(m.group(3)), os.path.basename(os.path.dirname(f)))].append(json.load(open(f)))
KEYS = ["agg_tok_s", "ttft_p50_ms", "ttft_p95_ms", "itl_p50_ms", "itl_p95_ms", "itl_p99_ms", "itl_max_ms"]
for model, conc in sorted({(k[0], k[1]) for k in runs}):
    rows = {}
    for (mo, c, v), js in runs.items():
        if (mo, c) == (model, conc):
            rows[v] = {k: statistics.median(j[k] for j in js) for k in KEYS} | {"n": len(js), "err": sum(j["errors"] for j in js)}
    ref = rows.get("vllm")
    print(f"\n{model}, {conc} streams\n")
    print("| variant | rounds | tok/s | TTFT p50 / p95 | ITL p50 | p95 | p99 | max | p99 / vLLM | TTFT p50 / vLLM | Pareto |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:-:|")
    for v, r in sorted(rows.items(), key=lambda x: x[1]["itl_p99_ms"]):
        front = not any(o["ttft_p50_ms"] <= r["ttft_p50_ms"] and o["itl_p99_ms"] <= r["itl_p99_ms"] and o is not r
                        and (o["ttft_p50_ms"] < r["ttft_p50_ms"] or o["itl_p99_ms"] < r["itl_p99_ms"]) for o in rows.values())
        rel = f"{r['itl_p99_ms'] / ref['itl_p99_ms']:.2f}x | {r['ttft_p50_ms'] / ref['ttft_p50_ms']:.2f}x" if ref else "- | -"
        print(f"| {v} | {r['n']}{' err ' + str(r['err']) if r['err'] else ''} | {r['agg_tok_s']:.0f} | {r['ttft_p50_ms']:.0f} / {r['ttft_p95_ms']:.0f} | "
              f"{r['itl_p50_ms']:.1f} | {r['itl_p95_ms']:.1f} | {r['itl_p99_ms']:.1f} | {r['itl_max_ms']:.0f} | {rel} | {'*' if front else ''} |")
