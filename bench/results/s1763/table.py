#!/usr/bin/env python3
"""#1763: default vs wave hold per checkpoint / phase / streams, with #1452's competitor rows (vLLM / llama-server) where present.
usage: table.py <results dir> [s1452 results dir]"""
import glob, json, os, re, sys

d = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else None
COMP = {"qwen27b-nvfp4": "vllm", "qwen27b-w4a16": "vllm", "qwen27b-q4_k_m": "llama-vulkan"}
cells = {}
for f in sorted(glob.glob(os.path.join(d, "*.json"))):
    m = re.match(r"(.+)\.(default|hold)\.(closed|poisson)_c(\d+)\.json$", os.path.basename(f))
    if m:
        cells.setdefault((m[1], m[3], int(m[4])), {})[m[2]] = json.load(open(f))
print("| checkpoint | phase | streams | default tok/s / TTFT p50 / ITL p99 / max | hold tok/s / TTFT p50 / ITL p99 / max | hold/default tok/s, p99 | competitor (#1452) tok/s / TTFT p50 / ITL p99 / max |")
print("|---|---|---|---|---|---|---|")
for (model, phase, n), v in sorted(cells.items()):
    def fmt(r):
        return f"{r['agg_tok_s']:.0f} / {r['ttft_p50_ms']:.0f} / {r['itl_p99_ms']:.1f} / {r['itl_max_ms']:.0f}" if r else "-"
    a, b = v.get("default"), v.get("hold")
    ratio = f"{b['agg_tok_s'] / a['agg_tok_s']:.2f}x, {b['itl_p99_ms'] / a['itl_p99_ms']:.2f}x" if a and b else "-"
    comp = "-"
    if ref and model in COMP:
        p = os.path.join(ref, f"{model}.{COMP[model]}.{phase}_c{n}.json")
        if os.path.exists(p):
            c = json.load(open(p)); comp = f"{COMP[model]} {c['agg_tok_s']:.0f} / {c['ttft_p50_ms']:.0f} / {c['itl_p99_ms']:.1f} / {c['itl_max_ms']:.0f}"
    print(f"| {model} | {phase} | {n} | {fmt(a)} | {fmt(b)} | {ratio} | {comp} |")
