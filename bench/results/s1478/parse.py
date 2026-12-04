#!/usr/bin/env python3
"""#1478: per-layer decode attention (split kernel + combine, sum of the per-dispatch minimum over the decode steps) from
SHARPLIGHT_MTL_PROFILE=1 SHARPLIGHT_PROFILE_TOP=400 logs (sweep2.sh RAW files). Layers are grouped by their prefill attention
time class when --every N is given (Gemma 4: every 6th layer is global): prints mean per group."""
import re, sys, collections, argparse

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--every", type=int, default=0, help="layers i with i %% every == every - 1 form the 'global' group")
a = ap.parse_args()
pat = re.compile(r"min\s+([0-9.]+) us\s+attention layers\.(\d+)\.attn( combine)? T=1,")
for f in a.files:
    text = open(f).read()
    dec = text.split("--- decode", 1)[-1]
    per = collections.defaultdict(float)
    for m in pat.finditer(dec):
        per[int(m.group(2))] += float(m.group(1))
    gpu = re.search(r"GPU ms/step: best ([0-9.]+)", text)
    groups = collections.defaultdict(list)
    for layer, us in per.items():
        g = "global" if a.every and layer % a.every == a.every - 1 else "all" if not a.every else "local"
        groups[g].append(us)
    s = " ".join(f"{g}={sum(v)/len(v):.1f}us/{len(v)}" for g, v in sorted(groups.items()))
    print(f"{f.split('/')[-1]:40s} {s} gpu_ms={gpu.group(1) if gpu else '?'}")
