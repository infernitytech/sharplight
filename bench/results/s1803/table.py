# Prints img/s (best run) per file and batch from run.sh's JSON lines: Sharplight with the SME share / the Accelerate share / integer tiles alone.
import json, collections, sys
rows = collections.OrderedDict()
for path in sys.argv[1:] or ['results.jsonl']:
    for line in open(path):
        if line.startswith('done'):
            continue
        j = json.loads(line)
        r = j['r']
        rows.setdefault((r.get('model'), path), {})[(j['engine'], r.get('batch'))] = r.get('minMs')
for (model, path), v in rows.items():
    cells = []
    for e in ['sharplight-sme', 'sharplight-acc', 'sharplight-int']:
        cells.append(' / '.join('-' if v.get((e, b)) is None else f"{b * 1000 / v[(e, b)]:.1f}" for b in (1, 8, 32)))
    print(f"| {model} | {path} | " + ' | '.join(cells) + ' |')
