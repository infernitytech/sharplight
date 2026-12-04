#!/usr/bin/env python3
# summary.py <dir> [base arm]: per batch size, the median over rounds of each arm's GPU ms min (BatchBench column) and its ratio to the base arm
import re, sys, statistics, collections, glob, os
d = sys.argv[1]
arms = {}
for f in sorted(glob.glob(f"{d}/*.txt")):
    rows = collections.defaultdict(list)
    for l in open(f):
        m = re.match(r"\| (\d+) \|[^|]*\|[^|]*\| ([\d.]+) / ([\d.]+), ([\d.]+);", l)
        if m:
            rows[int(m.group(1))].append(float(m.group(4)))
    arms[os.path.basename(f)[:-4]] = rows
base = sys.argv[2] if len(sys.argv) > 2 else next(iter(arms))
names = [base] + [a for a in arms if a != base]
print(f"{d}: rows | " + " | ".join(f"{a} GPU min" for a in names) + f"  (ratio to {base})")
for t in sorted(arms[base]):
    b = statistics.median(arms[base][t])
    cells = [f"{b:7.2f}"] + [f"{statistics.median(arms[a][t]):7.2f} ({statistics.median(arms[a][t]) / b:5.3f})" for a in names[1:] if arms[a].get(t)]
    print(f"  {t:3d} | " + " | ".join(cells) + f"  (n={len(arms[base][t])})")
