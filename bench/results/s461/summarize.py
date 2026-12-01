#!/usr/bin/env python3
"""Tables of the s461 runs (prefill tok/s, best of rounds and median of the medians of 5): e2e_* (old rules vs the defaults, run_e2e.sh),
bm_* (the defaults vs 64-row tiles, run_bm.sh, build before the tile rule) and tile_* (the final build against 128-row and 64-row tiles,
run_tile.sh)."""
import collections, glob, os, re, statistics
os.chdir(os.path.dirname(os.path.abspath(__file__)))
for kind, (a, b) in (("e2e", ("old", "new")), ("bm", ("new", "bm64")), ("tile", ("bm128", "def")), ("tile", ("bm128", "bm64"))):
    e = collections.defaultdict(list)
    for f in glob.glob(f"{kind}_*_r*.txt"):
        name, v = re.match(rf"{kind}_(.+)_([a-z0-9]+)_r\d+\.txt", f).groups()
        for line in open(f):
            if m := re.match(r"\[N=(\d+)\] prefill \d+ tok: best [\d.]+ ms = ([\d.]+) tok/s.*prefill median of 5: [\d.]+ ms = ([\d.]+)", line):
                e[(name, int(m[1]), v)].append((float(m[2]), float(m[3])))
    for name in sorted({k[0] for k in e}):
        print(f"\n## {kind} {name} Q4_K_M prefill tok/s ({a} vs {b})\n\n| N | {a} best | {b} best | | {a} median | {b} median | | runs |\n|---|---|---|---|---|---|---|---|")
        for n in sorted({k[1] for k in e if k[0] == name}):
            o, w = e[(name, n, a)], e[(name, n, b)]
            if not o or not w:
                continue
            ob, wb = max(x for x, _ in o), max(x for x, _ in w)
            om, wm = statistics.median(x for _, x in o), statistics.median(x for _, x in w)
            print(f"| {n} | {ob:.0f} | {wb:.0f} | {wb / ob - 1:+.1%} | {om:.0f} | {wm:.0f} | {wm / om - 1:+.1%} | {len(o)}/{len(w)} |")
