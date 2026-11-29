# #318: per variant (label words 1..n), best-of-rounds per-shape sums of the 3x3 convs and the model minimum.
import json, sys, collections
f, nwords = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4
best = collections.defaultdict(dict)
for line in open(f):
    r = json.loads(line)
    v = ' '.join(r['label'].split()[:nwords])
    for k, (us, n) in r['shapes'].items():
        k = k.split('x', 1)[1][:-2]
        best[v][k] = min(best[v].get(k, 1e18), us)
    best[v]['3x3 sum'] = min(best[v].get('3x3 sum', 1e18), r['conv3Ms'] * 1000)
    best[v]['model ms'] = min(best[v].get('model ms', 1e18), r['minMs'])
for v, d in sorted(best.items()):
    print(f"{v:28}", ' '.join(f"{k}={x:.0f}" if k != 'model ms' else f"{k}={x:.1f}" for k, x in d.items()))
