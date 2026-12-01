#!/usr/bin/env python3
"""usage: summarize.py ab.txt — per model: GPU min / median ms of each envab.sh arm and the median change of the last arm against the first."""
import collections, statistics, sys
d = collections.defaultdict(list); arms = []; models = []
for l in open(sys.argv[1]):
    if not l.startswith('r'): continue
    p = l.split(); d[(p[1], p[3])].append(float(p[7]))
    if p[1] not in models: models.append(p[1])
    if p[3] not in arms: arms.append(p[3])
for m in models:
    cols = [f"{a}: min {min(d[(m, a)]):.3f} med {statistics.median(d[(m, a)]):.3f}" for a in arms if d[(m, a)]]
    first, last = statistics.median(d[(m, arms[0])]), statistics.median(d[(m, arms[-1])])
    print(f"{m:22s} " + " | ".join(cols) + f" | {100 * (last / first - 1):+.1f} %")
