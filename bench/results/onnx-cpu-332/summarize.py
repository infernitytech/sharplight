# #332: per (model, batch, config, variant): the Winograd-candidate convs (ResNet-50 64x56x56 / 128x28x28 / 256x14x14, Mask R-CNN mask head
# 256x14x14), the direct 7x7x512 (or 512x20x15) control and the model minimum, best and median over the rounds (ms).
# usage: summarize.py <file.jsonl> [variant ...]
import json, sys, collections, statistics as st
CAND = ['64x56x56', '128x28x28', '256x14x14']
cells = collections.defaultdict(lambda: collections.defaultdict(list))
for line in open(sys.argv[1]):
    r = json.loads(line)
    v, cfg = r['label'].split()[:2]
    if sys.argv[2:] and v not in sys.argv[2:]: continue
    s = collections.Counter()
    for k, (us, n) in r['shapes'].items():
        s[k.split('x', 1)[1].split('>')[0]] += us / 1000
    d = {k: s[k] for k in CAND if k in s}
    d['sum'] = sum(d.values())
    if r['model'].startswith('mask'): d = {'256x14x14': s['256x14x14'], 'sum': s['256x14x14']}
    d['ctl'] = s['512x7x7'] + s['512x20x15']
    d['model'] = r['minMs']
    d['load'] = float(r['label'].split('load')[1])
    d['parity'] = bool(r['parity'])
    cells[r['model'], r['batch'], cfg][v].append(d)
for key, vs in sorted(cells.items()):
    print(*key)
    for v, ds in vs.items():
        f = lambda k: f"{min(d[k] for d in ds):.2f}/{st.median(d[k] for d in ds):.2f}"
        print(f"  {v:8} n={len(ds)}", ' '.join(f"{k}={f(k)}" for k in ds[0] if k not in ('load', 'parity')),
              f"load<={max(d['load'] for d in ds):.0f}", '' if all(d['parity'] for d in ds) else 'PARITY FAIL')
