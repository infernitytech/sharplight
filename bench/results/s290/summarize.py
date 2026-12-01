#!/usr/bin/env python3
"""#674 A/B table of ab.sh's loadgen rounds: every round, then the median per arm and round.
usage: summarize.py <serve dir> <name>"""
import glob, json, re, statistics, sys
D, NAME = sys.argv[1], sys.argv[2]
K = [("agg_tok_s", "{:.0f}"), ("ttft_p50_ms", "{:.0f}"), ("ttft_p95_ms", "{:.0f}"), ("itl_mean_ms", "{:.2f}"), ("itl_p95_ms", "{:.1f}"),
     ("itl_p99_ms", "{:.1f}"), ("itl_max_ms", "{:.1f}")]
PAT = re.compile(rf"serve_sharplight_{re.escape(NAME)}_(fix|main)_(\d+)_c16_r(\d+)\.json$")
runs = {}
print("| arm | server | round | tok/s | TTFT p50 | TTFT p95 | ITL mean | p95 | p99 | max |")
print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
files = [f for f in glob.glob(f"{D}/serve_sharplight_{NAME}_*_c16_r*.json") if PAT.search(f)]
for f in sorted(files, key=lambda f: (int(PAT.search(f)[2]), PAT.search(f)[1], int(PAT.search(f)[3]))):
    m = PAT.search(f); j = json.load(open(f))
    runs.setdefault((m[1], m[3]), []).append(j)
    print(f"| {m[1]} | {m[2]} | r{m[3]} | " + " | ".join(fmt.format(j[k]) for k, fmt in K) + " |")
print("\n| arm | round | servers | tok/s | TTFT p50 | TTFT p95 | ITL mean | p95 | p99 | max |")
print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for (a, r), js in sorted(runs.items(), key=lambda x: (x[0][1], x[0][0])):
    print(f"| {a} | r{r} | {len(js)} | " + " | ".join(fmt.format(statistics.median(j[k] for j in js)) for k, fmt in K) + " |")
