# Prints img/s (best run) per file and batch from results.jsonl of run.sh: Sharplight share 0 / share 40 / ORT CPU EP.
import json, collections
rows = collections.OrderedDict()
for line in open(__import__('sys').argv[1] if len(__import__('sys').argv) > 1 else 'results.jsonl'):
    if line.startswith('done'):
        continue
    j = json.loads(line)
    r = j['r']
    key = r.get('model') if j['engine'] != 'ort-cpu' else f"{r.get('model')}-{r.get('precision')}"
    rows.setdefault(key, {})[(j['engine'], r.get('batch'))] = r.get('minMs')
for k, v in rows.items():
    cells = []
    for e in ['sharplight-share0', 'sharplight-share40', 'ort-cpu']:
        cells.append(' / '.join('-' if v.get((e, b)) is None else f"{b * 1000 / v[(e, b)]:.1f}" for b in (1, 8, 32)))
    print(f"| {k} | " + ' | '.join(cells) + ' |')
