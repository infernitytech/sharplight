# Prints img/s (best run) per file and batch from results.jsonl of run.sh: main / old lowering with #1795's hybrid / this branch.
import json, collections, sys
rows = collections.OrderedDict()
for line in open(sys.argv[1] if len(sys.argv) > 1 else 'results.jsonl'):
    if line.startswith('done'):
        continue
    j = json.loads(line)
    r = j['r']
    if not r:
        continue
    rows.setdefault(r.get('model'), {})[(j['engine'], r.get('batch'))] = (r.get('minMs'), r.get('parityOk'))
for k, v in rows.items():
    cells = []
    for e in ['main', 'old', 'new']:
        cells.append(' / '.join('-' if v.get((e, b)) is None else f"{b * 1000 / v[(e, b)][0]:.1f}" + ('' if v[(e, b)][1] else '!') for b in (1, 8, 32)))
    print(f"| {k} | " + ' | '.join(cells) + ' |')
