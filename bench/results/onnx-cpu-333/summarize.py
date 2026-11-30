# #333: best-of-rounds per (model, batch, config, variant): per-shape sums of the 3x3 convs (us, w = Winograd, d = direct), their sum, model min.
# usage: summarize.py <ab.jsonl> [variant ...]
import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1])]
best = collections.defaultdict(dict)
for r in rows:
    w = r['label'].split()
    key = (r['model'], r['batch'], w[1]); v = w[0]
    d = best[key].setdefault(v, {})
    for k, (us, n) in r['shapes'].items():
        k = k.split('x', 1)[1]
        d[k] = min(d.get(k, 1e18), us)
    d['3x3'] = min(d.get('3x3', 1e18), r['conv3Ms'] * 1000)
    d['model'] = min(d.get('model', 1e18), r['minMs'])
    d['n'] = d.get('n', 0) + 1
    if not r['parity']: d['PARITY FAIL'] = 1
for key in sorted(best):
    print(*key)
    for v, d in sorted(best[key].items()):
        print(f"  {v:9}", ' '.join(f"{k}={x:.0f}" if k != 'model' else f"{k}={x:.1f}" for k, x in d.items()))
