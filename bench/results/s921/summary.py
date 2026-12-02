#!/usr/bin/env python3
# summary.py <dir>...: per batch size, the median over rounds of each arm's wall ms median and GPU ms min (BatchBench columns), blk vs f32
import re, sys, statistics, collections
for d in sys.argv[1:]:
    arms = {}
    for arm in ("blk", "f32"):
        rows = collections.defaultdict(lambda: ([], []))
        for l in open(f"{d}/{arm}.txt"):
            m = re.match(r"\| (\d+) \|[^|]*\|[^|]*\| ([\d.]+) / ([\d.]+), ([\d.]+);", l)
            if m:
                rows[int(m.group(1))][0].append(float(m.group(3))); rows[int(m.group(1))][1].append(float(m.group(4)))
        arms[arm] = rows
    print(f"{d}: rows | blk wall median / GPU min | f32 wall median / GPU min | blk/f32 (GPU)")
    for t in sorted(arms["blk"]):
        b, f = arms["blk"][t], arms["f32"][t]
        bw, bg, fw, fg = (statistics.median(v) for v in (b[0], b[1], f[0], f[1]))
        print(f"  {t:3d} | {bw:7.2f} / {bg:7.2f} | {fw:7.2f} / {fg:7.2f} | {bg / fg:5.3f}  (n={len(b[0])})")
