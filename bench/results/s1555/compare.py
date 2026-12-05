#!/usr/bin/env python3
"""#1555: closed-loop / Poisson rows of a --max-itl-ms 20 cell next to its default row (and vLLM) — tok/s, TTFT p50, ITL p99.
usage: compare.py <new results dir> <s1452 results dir> <model> [<new dir for the default rows>]"""
import json, os, sys
new, old, model = sys.argv[1:4]
newdef = sys.argv[4] if len(sys.argv) > 4 else None
def row(d, label, phase):
    f = os.path.join(d, f"{model}.{label}.{phase}.json")
    if not os.path.exists(f):
        return None
    j = json.load(open(f))
    return j["agg_tok_s"], j["ttft_p50_ms"], j.get("itl_p99_ms")
cols = [("default (#1452)", old, "sharplight-cuda"), ("itl20 (#1452)", old, "sharplight-cuda-itl20")]
if newdef:
    cols.append(("default (now)", newdef, "sharplight-cuda"))
cols += [("itl20 (#1555)", new, "sharplight-cuda-itl20"), ("vLLM", old, "vllm")]
print(f"| {model} | " + " | ".join(c[0] for c in cols) + " |")
print("|---|" + "---|" * len(cols))
for phase in ["closed_c1", "closed_c4", "closed_c16", "closed_c64", "poisson_c4", "poisson_c16", "poisson_c64", "long_c16"]:
    cells = []
    for _, d, label in cols:
        r = row(d, label, phase)
        cells.append("-" if r is None else f"{r[0]:,.0f} / {r[1]:,.0f} / {r[2]:.1f}" if r[2] is not None else f"{r[0]:,.0f} / {r[1]:,.0f}")
    print(f"| {phase} | " + " | ".join(cells) + " |")
