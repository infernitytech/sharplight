#!/usr/bin/env python3
# benchmarks #619: per model and configuration, the wall ms min of every round (min over its reps) and their minimum, from run.sh's output.
# usage: summary.py <file> [--field wall|gpu]
import re, sys
from collections import defaultdict
field = 2 if '--field' in sys.argv and sys.argv[sys.argv.index('--field') + 1] == 'gpu' else 0
data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
model = None
for line in open(sys.argv[1]):
    if line.startswith('#'):
        m = re.match(r'# round \d+ (\S+)', line)
        model = m.group(1) if m else model
        continue
    parts = line.split()
    if not parts or model is None:
        continue
    for rows, a, b, c in re.findall(r'(\d+) : ([\d.]+) / ([\d.]+), ([\d.]+)', line):
        data[model][parts[0]][int(rows)].append(float((a, b, c)[field]))
for model, cfgs in data.items():
    print(f'## {model} ({"GPU" if field else "wall"} ms min; rounds ...; min of rounds)')
    for cfg, rows in cfgs.items():
        print(f'{cfg:5} ' + '  '.join(f'{r}: ' + ' '.join(f'{v:.2f}' for v in vals) + f' | {min(vals):.2f}' for r, vals in sorted(rows.items())))
