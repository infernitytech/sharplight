"""benchmarks §281 (#608): the measured critical path of each arm of one model, launches over 20 µs. usage (from the repo root): path.py DIR model arm..."""
import sys, glob; sys.path.insert(0, 'bench/results/s608'); from cp import *
d, m = sys.argv[1], sys.argv[2]
w = times(glob.glob(f'{d}/{m}.*.times'))
def path(seg, si, wf):
    D = deps_of(seg); fin = []; arg = []
    for l, dd in zip(seg, D):
        b = max(dd, key=lambda x: fin[x], default=None)
        fin.append((fin[b] if b is not None else 0) + wf(l)); arg.append(b)
    j = max(range(len(seg)), key=lambda k: fin[k]); out = []
    while j is not None: out.append(j); j = arg[j]
    return out[::-1], fin
for arm in sys.argv[3:]:
    segs = parse(f'{d}/{m}.{arm}.order')
    for si, s in enumerate(segs):
        p, fin = path(s, si, lambda l: w.get((si, l['idx']), 0))
        print(arm, 'seg', si, 'cp', round(max(fin),1))
        for j in p:
            l = s[j]; t = w.get((si, l['idx']), 0)
            if t > 20: print(f"   {j:4d} idx {l['idx']:4d} {t:8.1f}us est-bytes {(l['rb']+l['wb'])/1.5e6:7.1f} flops {l['flops']/1e8:7.1f} {l['name'][:90]}")
