#!/usr/bin/env python3
"""Tables of the s223 runs: MatMulPrefill (best of 2, old vs new) and prefill tok/s (best of rounds, median of the medians of 5)."""
import collections, glob, os, re, statistics
os.chdir(os.path.dirname(os.path.abspath(__file__)))
mb = collections.defaultdict(list)
for f in glob.glob("mb_*_rows*.txt"):
    tag = re.match(r"mb_([a-z]+)\d_rows", f)[1]
    for line in open(f):
        if m := re.match(r"BENCH matmul (\S+) T=(\d+) (\S+)\s+([\d.]+) ms", line):
            mb[(m[1], int(m[2]), m[3], tag)].append(float(m[4]))
print("## MatMulPrefill, best of 2, ms: old / new (new/old)")
rows = sorted({k[1] for k in mb})
for t in ("q4_k", "q5_k"):
    print(f"\n| {t} | " + " | ".join(str(r) for r in rows) + " |\n|---|" + "---|" * len(rows))
    for s in dict.fromkeys(k[2] for k in mb if k[0] == t):
        cells = []
        for r in rows:
            o, n = min(mb[(t, r, s, "old")]), min(mb[(t, r, s, "new")])
            cells.append(f"{o:.3f} / {n:.3f} ({n / o:.2f}x)")
        print(f"| {s} | " + " | ".join(cells) + " |")
e = collections.defaultdict(list)
for f in glob.glob("e2e_*_r*.txt"):
    name, v = re.match(r"e2e_(.+?)(?:-low)?_(old|new)_r\d", f).groups()
    for line in open(f):
        if m := re.match(r"\[N=(\d+)\] prefill \d+ tok: best [\d.]+ ms = ([\d.]+) tok/s.*prefill median of 5: [\d.]+ ms = ([\d.]+)", line):
            e[(name, int(m[1]), v)].append((float(m[2]), float(m[3])))
for name in sorted({k[0] for k in e}):
    print(f"\n## {name} Q4_K_M prefill tok/s\n\n| N | old best | new best | | old median | new median | | runs |\n|---|---|---|---|---|---|---|---|")
    for n in sorted({k[1] for k in e if k[0] == name}):
        o, w = e[(name, n, "old")], e[(name, n, "new")]
        ob, wb = max(x for x, _ in o), max(x for x, _ in w)
        om, wm = statistics.median(x for _, x in o), statistics.median(x for _, x in w)
        print(f"| {n} | {ob:.0f} | {wb:.0f} | {wb / ob - 1:+.1%} | {om:.0f} | {wm:.0f} | {wm / om - 1:+.1%} | {len(o)}/{len(w)} |")
