#!/usr/bin/env python3
"""ab.sh output → per (type, shape): median over rounds of always / cond (each round: sum of its two always over its two cond
launches, ABBA), min over all cond / always processes, and the per-round ratios."""
import sys, statistics, collections
d = collections.defaultdict(lambda: collections.defaultdict(list))
for f in sys.argv[1:]:
    for line in open(f):
        p = line.split()
        if len(p) == 5 and p[1] in ("cond", "always"):
            d[(p[2], p[3])][(p[0], p[1])].append(float(p[4]))
print("| format | shape | cond min | always min | always / cond (median of rounds) | rounds |")
print("|---|---|---:|---:|---:|---|")
for (t, s) in sorted(d):
    v = d[(t, s)]
    rounds = sorted({r for r, _ in v})
    ratios = [sum(v[(r, "always")]) / sum(v[(r, "cond")]) for r in rounds if v[(r, "always")] and len(v[(r, "always")]) == len(v[(r, "cond")])]
    mins = {k: min(x for (r, kk), xs in v.items() if kk == k for x in xs) for k in ("cond", "always")}
    med = (statistics.median(ratios) - 1) * 100
    print(f"| {t} | {s} | {mins['cond']:.1f} | {mins['always']:.1f} | {med:+.1f} % | {' '.join(f'{(x - 1) * 100:+.0f}' for x in ratios)} |")
