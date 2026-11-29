#!/usr/bin/env python3
"""crossover.txt -> per (tier, threads, shape): min over rounds of us per expert, GEMM / int-dot ratio per item count."""
import re, sys, collections
best = collections.defaultdict(lambda: float("inf"))
for line in open(sys.argv[1] if len(sys.argv) > 1 else "bench/results/s174/crossover.txt"):
    m = re.match(r"\d+ (\S+) threads=(\d+) min_items=(\d+) load=\S+ (\S+ K=\d+ N=\d+): (.*) us per expert", line)
    if not m:
        continue
    for n, us in re.findall(r"n=(\d+) ([\d.]+)", m[5]):
        key = (m[1], int(m[2]), m[4], int(n), "gemm" if m[3] == "5" else "dot")
        best[key] = min(best[key], float(us))
shapes = sorted({k[:3] for k in best}, key=lambda k: (k[0], k[1], k[2]))
counts = sorted({k[3] for k in best})
print(f"{'tier':11} {'thr':>3} {'shape':22} " + " ".join(f"{'n=' + str(n):>6}" for n in counts) + "   (GEMM time / int-dot time; < 1 = GEMM faster)")
for s in shapes:
    cells = []
    for n in counts:
        g, d = best.get(s + (n, "gemm")), best.get(s + (n, "dot"))
        cells.append(f"{g / d:6.2f}" if g and d else f"{'-':>6}")
    print(f"{s[0]:11} {s[1]:3} {s[2]:22} " + " ".join(cells))
