#!/usr/bin/env python3
"""Summarizes bench/results/s622/{onerow,ab}.txt: per variant the range over runs (OneRowTime best / median us; decode tok/s)."""
import re, sys, collections, os
d = os.path.dirname(os.path.abspath(__file__))
# usage: summary.py [ab file, default ab.txt]; packed/ holds the first round (workers packed by CCD) with its own copy of the inputs
rows = collections.defaultdict(list)
for line in open(os.path.join(d, 'onerow.txt')):
    m = re.search(r'pin=(\S+) run=\d+ .*?(\d+) threads, (\S+) \[.*?\], (\d+) rows: (\d+) us \(median (\d+)\)', line)
    if m:
        pin, t, shape, r, best, med = m.groups()
        rows[(int(t), shape, int(r), pin)].append((int(best), int(med)))
print('OneRowTime: threads shape rows | pin: best range / median range (us)')
for key in sorted({k[:3] for k in rows}):
    cells = []
    for pin in ('0', 'core', 'cache'):
        v = rows.get(key + (pin,), [])
        if v:
            b = sorted(x[0] for x in v); md = sorted(x[1] for x in v)
            cells.append(f'{pin}: {b[0]}-{b[-1]} / {md[0]}-{md[-1]}')
    print(key, ' | '.join(cells))
dec = collections.defaultdict(list)
pre = collections.defaultdict(list)
for line in open(os.path.join(d, sys.argv[1] if len(sys.argv) > 1 else 'ab.txt')):
    m = re.search(r'threads=(\d+) dense=(\d) pin=(\S+) .*\(([\d.]+) tok/s\) \| generated: \d+ tok, ([\d.]+) tok/s', line)
    if m:
        t, dn, pin, ptps, tps = m.groups()
        key = (int(t), 'dense' if dn == '1' else 'aqlm', pin)
        dec[key].append(float(tps))
        pre[key].append(float(ptps))
def median(v):
    return (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2
for name, table in (('decode', dec), ('prompt', pre)):
    print(f'{name} tok/s: threads path | pin: min-max (median, runs)')
    for key in sorted({k[:2] for k in table}):
        cells = []
        for pin in ('0', 'core', 'cache'):
            v = sorted(table.get(key + (pin,), []))
            if v:
                cells.append(f'{pin}: {v[0]:.1f}-{v[-1]:.1f} ({median(v):.1f}, {len(v)})')
        print(key, ' | '.join(cells))
