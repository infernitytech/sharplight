"""benchmarks §281 (#608): fit a static duration estimate c + max(bytes / B, flops / F) to the measured per-launch times, then rank
the arms by the critical path under the estimate and under the measured times. usage: fit.py DIR"""
import sys, os, glob, math, itertools
sys.path.insert(0, os.path.dirname(__file__)); from cp import *
# §279 medians (GPU ms): a271 main direct fallback
MEAS = {'yolo11n-face': (0.569, 0.578, 0.565, 0.569), 'yolov8n-seg': (0.696, 0.708, 0.715, 0.693), 'yolov10n': (0.569, 0.578, 0.587, 0.569),
        'segformer-b0': (1.439, 1.428, 1.445, 1.441), 'scrfd-10g': (0.848, 0.843, 0.844, 0.846), 'fasterrcnn-12-photo': (5.130, 5.375, 5.396, 5.119),
        'maskrcnn-12-photo': (10.27, 10.18, 10.22, 10.26), 'dpt-hybrid-midas': (5.935, 5.868, 5.911, 5.937), 'yolov3-12': (1.500, 1.500, 1.483, 1.501),
        'resnet101-duc-12': (17.78, 17.47, 17.75, 17.82), 'retinanet-9': (3.439, 3.388, 3.360, 3.403), 'ppocrv5-det': (1.545, 1.557, 1.550, 1.545)}
d = sys.argv[1]
data = {}
for m in MEAS:
    w = times(glob.glob(f'{d}/{m}.*.times'))
    data[m] = (w, {a: parse(f'{d}/{m}.{a}.order') for a in ARMS})

def est(c, B, F):
    return lambda l: c + max((l['rb'] + l['wb']) / B, l['flops'] / F)

def err(f):
    e = []
    for m, (w, arms) in data.items():
        for i, s in enumerate(arms['main']):
            for l in s:
                t = w.get((i, l['idx']))
                if t and t > 0: e.append(math.log(f(l) / t) ** 2)
    return math.sqrt(sum(e) / len(e))

best = min(((err(est(c, B, F)), c, B, F) for c in (1, 2, 3, 4) for B in (2e5, 4e5, 7e5, 1e6, 1.5e6) for F in (1e6, 3e6, 1e7, 3e7, 1e8)))
print('fit: log-rms %.3f c %g B %g F %g' % best)
f = est(*best[1:])

def pick(costs, thr):
    base = costs[1]; k = min(range(4), key=lambda a: costs[a])
    return k if costs[k] < base * (1 - thr) else 1

for thr in (0.0, 0.005, 0.01, 0.015):
    gs = {'measured-times cp': 0.0, 'estimate cp': 0.0, 'oracle': 0.0}
    rows = []
    for m, (w, arms) in data.items():
        meas = MEAS[m]
        cm = [sum(critical(s, w, i) for i, s in enumerate(arms[a])) for a in ARMS]
        ce = [sum(critical(s, {(i, l['idx']): f(l) for l in s}, i) for i, s in enumerate(arms[a])) for a in ARMS]
        km, ke = pick(cm, thr), pick(ce, thr)
        gs['measured-times cp'] += math.log(meas[km] / meas[1]); gs['estimate cp'] += math.log(meas[ke] / meas[1])
        gs['oracle'] += math.log(min(meas) / meas[1])
        rows.append(f'  {m:22s} measured-times pick {ARMS[km]:8s} ({100*(meas[km]/meas[1]-1):+5.1f} %)  estimate pick {ARMS[ke]:8s} ({100*(meas[ke]/meas[1]-1):+5.1f} %)')
    print(f'threshold {thr*100:.1f} %: ' + ', '.join(f'{k} {100*(math.exp(v/len(data))-1):+.2f} %' for k, v in gs.items()))
    if thr == 0.01: print('\n'.join(rows))
