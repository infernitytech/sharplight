"""benchmarks §281 (#608): can a duration estimate known at lowering time (bytes touched, blocks) rank the arms as the measured
per-launch times do? usage: est.py DIR model..."""
import sys, glob, math, os
sys.path.insert(0, os.path.dirname(__file__)); from cp import *

def est_bytes(l, bw=0.7e6, c=2.0):  # µs: bytes / (bytes per µs) + a fixed launch cost
    return c + (l['rb'] + l['wb']) / bw

def est_waves(l, c=2.0):
    return c + (math.ceil(l['blocks'] / l['resident']) if l['resident'] > 0 else 1) * 5.0

def west(segs, f): return {(i, l['idx']): f(l) for i, s in enumerate(segs) for l in s}

if __name__ == '__main__':
    d = sys.argv[1]
    for m in sys.argv[2:]:
        w = times(glob.glob(f'{d}/{m}.*.times'))
        segs0 = parse(f'{d}/{m}.main.order')
        xs = [(w.get((i, l['idx']), 0.0), est_bytes(l)) for i, s in enumerate(segs0) for l in s]
        mx = sum(a for a, _ in xs) / len(xs); my = sum(b for _, b in xs) / len(xs)
        cov = sum((a - mx) * (b - my) for a, b in xs); va = sum((a - mx) ** 2 for a, _ in xs); vb = sum((b - my) ** 2 for _, b in xs)
        print(f'{m}: corr(measured, bytes estimate) {cov / math.sqrt(va * vb):.2f}')
        for arm in ARMS:
            segs = parse(f'{d}/{m}.{arm}.order')
            row = []
            for name, f in [('bytes', est_bytes), ('waves', est_waves)]:
                we = west(segs, f)
                row.append(f'{name} cp {sum(critical(s, we, i) for i, s in enumerate(segs)):9.1f}')
            mcp = sum(critical(s, w, i) for i, s in enumerate(segs))
            print(f'  {arm:9s} measured cp {mcp:9.1f}  ' + '  '.join(row))
