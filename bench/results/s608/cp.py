"""benchmarks §281 (#608): weighted critical path of each arm's captured graph (edges dumped by SHARPLIGHT_TMP608_DUMP,
per-launch times by SHARPLIGHT_TMP608_TIMES; see instrument.patch). usage: cp.py DIR model... (arms a271 main direct fallback)."""
import sys, glob, collections
ARMS = ['a271', 'main', 'direct', 'fallback']

def parse(path):
    segs = []
    for l in open(path):
        if l.startswith('#'):
            segs.append([]); continue
        f = l.rstrip('\n').split(' ')
        segs[-1].append(dict(pos=int(f[0]), idx=int(f[1]), stream=int(f[2]), lib=f[3] == '1',
                             deps=[int(x) for x in f[4].split(',') if x], grid=f[5], name=f[6],
                             rb=int(f[7]), wb=int(f[8]), threads=int(f[9]), resident=int(f[10]),
                             blocks=eval(f[5].replace('x', '*')), flops=float(f[11]) if len(f) > 11 else 0.0))
    return segs

def times(paths):
    w = collections.defaultdict(list)
    for p in paths:
        for l in open(p):
            s, i, us = l.split(); w[(int(s), int(i))].append(float(us))
    return {k: min(v) for k, v in w.items()}

def deps_of(seg):
    last = -1; out = []
    for l in seg:
        d = list(l['deps'])
        if l['lib']:
            if last >= 0 and last not in d: d.append(last)
            last = l['pos']
        out.append(d)
    return out

def critical(seg, w, si, gap=0.0):
    D = deps_of(seg); fin = []
    for l, d in zip(seg, D):
        fin.append(max((fin[x] for x in d), default=0.0) + w.get((si, l['idx']), 0.0) + gap)
    return max(fin, default=0.0)

def streams(seg, w, si, gap=0.0):
    """Each stream runs its launches in order; a launch starts after its stream's previous one and its dependencies (no SM sharing)."""
    D = deps_of(seg); fin = []; tail = collections.defaultdict(float)
    for l, d in zip(seg, D):
        st = max([tail[l['stream']]] + [fin[x] for x in d]) + gap
        fin.append(st + w.get((si, l['idx']), 0.0)); tail[l['stream']] = fin[-1]
    return max(fin, default=0.0)

def share(l):
    return min(1.0, l['blocks'] / l['resident']) if l['resident'] > 0 else 1.0

def area(seg, w, si):
    """GPU-time lower bound: each launch occupies its share of the resident block slots for its duration."""
    return sum(w.get((si, l['idx']), 0.0) * share(l) for l in seg)

def total(seg, w, si): return sum(w.get((si, l['idx']), 0.0) for l in seg)

if __name__ == '__main__':
    d = sys.argv[1]
    for m in sys.argv[2:]:
        w = times(glob.glob(f'{d}/{m}.*.times'))
        for arm in ARMS:
            segs = parse(f'{d}/{m}.{arm}.order')
            cp = sum(critical(s, w, i) for i, s in enumerate(segs))
            cp2 = sum(critical(s, w, i, 2.0) for i, s in enumerate(segs))
            st = sum(streams(s, w, i) for i, s in enumerate(segs))
            tot = sum(total(s, w, i) for i, s in enumerate(segs))
            ar = sum(max(critical(s, w, i), area(s, w, i)) for i, s in enumerate(segs))
            print(f'{m:22s} {arm:9s} launches {sum(map(len, segs)):5d} cp {cp:9.1f} cp+2us {cp2:9.1f} streams {st:9.1f} max(cp,area) {ar:9.1f} sum {tot:9.1f}')
