#!/usr/bin/env python3
"""Tables of the s612 runs (prefill tok/s, best of rounds and median of the medians of 5). tile_*: run_tile.sh (old = MQN_SKIP=0 with
#461's tile rule, i.e. main before #612; def = the new kernel with #461's rule; bm128 = the new kernel with 128-row tiles, the new default)."""
import collections, glob, os, re, statistics, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
pairs = [tuple(p.split(":")) for p in sys.argv[1:]] or [("old", "bm128"), ("def", "bm128"), ("old", "def")]
e = collections.defaultdict(list)
for f in glob.glob("tile_*_r*.txt"):
    name, v = re.match(r"tile_(.+)_([a-z0-9]+)_r\d+\.txt", f).groups()
    for line in open(f):
        if m := re.match(r"\[N=(\d+)\] prefill \d+ tok: best [\d.]+ ms = ([\d.]+) tok/s.*prefill median of 5: [\d.]+ ms = ([\d.]+)", line):
            e[(name, int(m[1]), v)].append((float(m[2]), float(m[3])))
for a, b in pairs:
    for name in sorted({k[0] for k in e}):
        print(f"\n## {name} Q4_K_M prefill tok/s ({a} vs {b})\n\n| N | {a} best | {b} best | | {a} median | {b} median | | runs |\n|---|---|---|---|---|---|---|---|")
        for n in sorted({k[1] for k in e if k[0] == name}):
            o, w = e[(name, n, a)], e[(name, n, b)]
            if not o or not w:
                continue
            ob, wb = max(x for x, _ in o), max(x for x, _ in w)
            om, wm = statistics.median(x for _, x in o), statistics.median(x for _, x in w)
            print(f"| {n} | {ob:.0f} | {wb:.0f} | {wb / ob - 1:+.1%} | {om:.0f} | {wm:.0f} | {wm / om - 1:+.1%} | {len(o)}/{len(w)} |")
