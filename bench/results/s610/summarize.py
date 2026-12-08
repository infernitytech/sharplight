#!/usr/bin/env python3
"""Tables of the s610 runs (run_tile.sh; prefill tok/s, best of rounds and median of the medians of 5): def vs m65 (int8 GEMM from 65 rows
on 128-row tiles), def vs m65bm64 (from 65 rows on 64-row tiles) and m65 vs m65bm64."""
import collections, glob, os, re, statistics
os.chdir(os.path.dirname(os.path.abspath(__file__)))
e = collections.defaultdict(list)
for f in glob.glob("tile_*_r*.txt"):
    name, v = re.match(r"tile_(.+)_([a-z0-9]+)_r\d+\.txt", f).groups()
    for line in open(f):
        if m := re.match(r"\[N=(\d+)\] prefill \d+ tok: best [\d.]+ ms = ([\d.]+) tok/s.*prefill median of 5: [\d.]+ ms = ([\d.]+)", line):
            e[(name, int(m[1]), v)].append((float(m[2]), float(m[3])))
for a, b in (("def", "m65"), ("def", "m65bm64"), ("m65", "m65bm64")):
    for name in sorted({k[0] for k in e}):
        print(f"\n## {name} Q4_K_M prefill tok/s ({a} vs {b})\n\n| N | {a} best | {b} best | | {a} median | {b} median | | runs |\n|---|---|---|---|---|---|---|---|")
        for n in sorted({k[1] for k in e if k[0] == name}):
            o, w = e[(name, n, a)], e[(name, n, b)]
            if not o or not w:
                continue
            ob, wb = max(x for x, _ in o), max(x for x, _ in w)
            om, wm = statistics.median(x for _, x in o), statistics.median(x for _, x in w)
            print(f"| {n} | {ob:.0f} | {wb:.0f} | {wb / ob - 1:+.1%} | {om:.0f} | {wm:.0f} | {wm / om - 1:+.1%} | {len(o)}/{len(w)} |")
