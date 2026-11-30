#!/usr/bin/env python3
"""Per (tier, model, prompt): best-of-rounds tok/s for each item threshold, relative to 16 (threshold.txt -> table)."""
import re, sys, collections
rows = collections.defaultdict(list)
for line in open(sys.argv[1] if len(sys.argv) > 1 else "bench/results/s174/threshold.txt"):
    m = re.match(r"(\d+) (\S+) (\S+) P=(\d+) min_items=(\d+) best \d+ ms = ([\d.]+) tok/s", line)
    if m:
        rows[(m[2], m[3][:12], int(m[4]))].append((int(m[5]), float(m[6])))
items = sorted({n for v in rows.values() for n, _ in v})
print(f"{'tier':11} {'model':12} {'P':>4} " + " ".join(f"{n:>13}" for n in items) + "  (best tok/s over rounds, x of 16; n = rounds)")
for key in sorted(rows, key=lambda k: (k[0], k[1], k[2])):
    best = {n: max(t for m, t in rows[key] if m == n) for n in items if any(m == n for m, _ in rows[key])}
    cnt = collections.Counter(m for m, _ in rows[key])
    ref = best.get(16)
    cells = [f"{best[n]:7.1f} {best[n] / ref:4.2f}x" if n in best and ref else f"{'-':>13}" for n in items]
    print(f"{key[0]:11} {key[1]:12} {key[2]:4} " + " ".join(cells) + f"  n={min(cnt.values())}")
