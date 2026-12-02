#!/usr/bin/env python3
"""Median wall ms per step of round*.txt by kernel (rounds 1-2: arm default = fused combine, native = hand-written kernel;
rounds 3-4 after #679: default = hand-written kernel, fused = SHARPLIGHT_ATTN_DECODE_FUSED_NATIVE=1), the median of the rounds' medians."""
import collections, glob, re, statistics, sys
d = collections.defaultdict(list)
for f in sorted(glob.glob(sys.argv[1] + "/round*.txt" if len(sys.argv) > 1 else "bench/results/s679/round*.txt")):
    rnd = int(re.search(r"round(\d+)", f).group(1))
    for line in open(f):
        m = re.match(r"(\S+) arm (\S+) (drafts (\d+)|plain runs 1 rows (\d+)) depth (\d+): median ([\d.]+)", line)
        if not m:
            continue
        model, arm = m.group(1), m.group(2)
        kernel = ("fused" if arm == "default" else "native") if rnd <= 2 else ("native" if arm == "default" else "fused")
        rows = int(m.group(4)) + 1 if m.group(4) else int(m.group(5))
        kind = "verify" if m.group(4) else "plain"
        d[(model, kind, rows, int(m.group(6)), kernel)].append(float(m.group(7)))
keys = sorted({k[:4] for k in d})
print("| model | step | rows | keys | fused | native | native/fused |\n|---|---|---|---|---|---|---|")
for k in keys:
    f, n = statistics.median(d[k + ("fused",)]), statistics.median(d[k + ("native",)])
    print(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {f:.2f} | {n:.2f} | {n / f:.2f} |")
