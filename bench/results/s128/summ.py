#!/usr/bin/env python3
"""Median over rounds of the GPU minimum per step (ms), per provider / rows / variant, and the change against base."""
import re, sys, statistics, collections
d = collections.defaultdict(list)
cur = None
for line in open(sys.argv[1]):
    m = re.match(r'=== \S+ round (\d+) (\S+) (\S+)', line)
    if m:
        cur = (m.group(2), m.group(3)); continue
    m = re.match(r'\| (\d+) \| [\d.]+ \| (\d+) / \d+ \| ([\d.]+) / ([\d.]+), ([\d.]+);', line)
    if m and cur:
        d[(cur[0], int(m.group(1)), cur[1])].append((float(m.group(5)), float(m.group(4)), int(m.group(2))))
variants = ['base', 'fused', 'probe', 'probefused']
print('| provider | rows | ' + ' | '.join(variants) + ' |')
print('|---|---|' + '---|' * len(variants))
for prov in ['vulkan', 'cuda']:
    for rows in [8, 16]:
        cells = []
        base = None
        for v in variants:
            xs = d.get((prov, rows, v))
            if not xs:
                cells.append('-'); continue
            g = statistics.median(x[0] for x in xs)
            if v == 'base':
                base = g; cells.append(f'{g:.2f} ({xs[0][2]} disp, n={len(xs)})')
            else:
                cells.append(f'{g:.2f} ({100*(g/base-1):+.1f} %, {xs[0][2]} disp)')
        print(f'| {prov} | {rows} | ' + ' | '.join(cells) + ' |')
