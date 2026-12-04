#!/usr/bin/env python3
"""#1237: per band, the best tile of each shape and the best common tile of a shape group (max slowdown vs each shape's best)."""
import csv, sys, collections
rows = [r for f in sys.argv[1:] for r in csv.reader(open(f))]
d = collections.defaultdict(dict)
for s, T, *t, us in rows:
    d[(s, int(T))][tuple(map(int, t))] = float(us)
CUR = {32: (32, 64, 1, 4, 4, 1), 64: (64, 64, 2, 4, 4, 1)}
CURD = {32: (32, 64, 1, 4, 4, 2), 64: (64, 64, 2, 4, 4, 1)}
for group in (["gateup"], ["o", "down", "qkv"]):
    for band, Ts in ((32, (17, 24, 32)), (64, (40, 48, 64))):
        keys = [(s, T) for s in group for T in Ts if (s, T) in d]
        common = set.intersection(*(set(d[k]) for k in keys))
        score = {t: max(d[k][t] / min(d[k].values()) for k in keys) for t in common}
        best = sorted(score, key=score.get)[:5]
        cur = (CURD if group == ["gateup"] else CUR)[band]
        print(f"== {group} band <= {band}: current {cur}: worst {score.get(cur, float('nan')):.3f} of best")
        for t in best:
            print(f"  {t}: worst {score[t]:.3f}  " + " ".join(f"{s}{T}={d[(s, T)][t]:.2f}({d[(s, T)].get(cur, float('nan')):.2f})" for s, T in keys))
