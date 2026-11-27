#!/usr/bin/env python3
"""Median over rounds of the GPU minimum per step (ms), per provider / rows / variant, and the change against the first variant."""
import re, sys, statistics, collections
d = collections.defaultdict(list)
order = []
cur = None
for line in open(sys.argv[1]):
    m = re.match(r'=== \S+ round (\d+) (\S+) (\S+)', line)
    if m:
        cur = (m.group(2), m.group(3))
        if cur[1] not in order:
            order.append(cur[1])
        continue
    m = re.match(r'\| (\d+) \| [\d.]+ \| (\d+) / \d+ \| ([\d.]+) / ([\d.]+), ([\d.]+);', line)
    if m and cur:
        d[(cur[0], int(m.group(1)), cur[1])].append((float(m.group(5)), int(m.group(2))))
rows_all = sorted({k[1] for k in d})
print('| provider | rows | ' + ' | '.join(order) + ' |')
print('|---|---|' + '---|' * len(order))
for prov in ['vulkan', 'cuda']:
    for rows in rows_all:
        cells, base = [], None
        for v in order:
            xs = d.get((prov, rows, v))
            if not xs:
                cells.append('-'); continue
            g = statistics.median(x[0] for x in xs)
            if base is None:
                base = g; cells.append(f'{g:.2f} (n={len(xs)}, {xs[0][1]} disp)')
            else:
                cells.append(f'{g:.2f} ({100 * (g / base - 1):+.1f} %, {xs[0][1]} disp)')
        print(f'| {prov} | {rows} | ' + ' | '.join(cells) + ' |')
