#!/usr/bin/env python3
"""Serving table of docs/benchmarks.md section 333 (#1021) from bench/s234_gate.sh serve output folders: per model and concurrency the
aggregate tok/s of every round for both engines, the ratio of the medians (Sharplight / vLLM), and medians of TTFT p50, ITL p50 / p99.
usage: s1021_summarize.py <serve out dir> [<serve out dir> ...]   (the rounds of several passes are pooled)"""
import collections, glob, json, os, re, statistics, sys

runs = collections.defaultdict(list)  # (model, conc, engine) -> [json]
for d in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(d, "serve_*_c*_r*.json"))):
        m = re.match(r"serve_(sharplight|vllm)_(.+)_c(\d+)_r\d+\.json$", os.path.basename(f))
        if not m:
            continue
        runs[(m[2], int(m[3]), m[1])].append(json.load(open(f)))

med = statistics.median
print("| model | streams | Sharplight tok/s | vLLM tok/s | **ratio** | SL TTFT p50 / ITL p50 / p99 ms | vLLM TTFT p50 / ITL p50 / p99 ms |")
print("|---|---:|---|---|---:|---|---|")
for model, conc in sorted({(k[0], k[1]) for k in runs}):
    s, v = runs.get((model, conc, "sharplight"), []), runs.get((model, conc, "vllm"), [])
    def tok(r): return " / ".join(f"{x['agg_tok_s']:.0f}" for x in r) or "-"
    def lat(r):
        if not r:
            return "-"
        return f"{med([x['ttft_p50_ms'] for x in r]):.0f} / {med([x['itl_p50_ms'] for x in r]):.1f} / {med([x.get('itl_p99_ms', float('nan')) for x in r]):.1f}"
    ratio = f"{med([x['agg_tok_s'] for x in s]) / med([x['agg_tok_s'] for x in v]):.2f}" if s and v else "-"
    print(f"| {model} | {conc} | {tok(s)} | {tok(v)} | **{ratio}** | {lat(s)} | {lat(v)} |")
