import sys; sys.path.insert(0, __import__('os').path.dirname(__file__)); from sched import *
CM = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
def levels_cost(p, lv, cm=CM):
    B = collections.defaultdict(list)
    for i, l in enumerate(lv): B[l].append(i)
    return sum(max(p[i]['w'] for i in b) + (cm if len(b) > 1 else 0) for b in B.values()), len(B)
def asap(p, P):
    lv = [0]*len(p)
    for j in range(len(p)): lv[j] = max((lv[i]+1 for i in P[j]), default=0)
    return lv
def local(p, P, lv, cm=CM, iters=50):
    n = len(p); S = [[] for _ in range(n)]
    for j in range(n):
        for i in P[j]: S[i].append(j)
    lv = lv[:]
    best = levels_cost(p, lv, cm)[0]
    for it in range(iters):
        improved = False
        for i in range(n):
            lo = max((lv[a]+1 for a in P[i]), default=0)
            hi = min((lv[s]-1 for s in S[i]), default=max(lv))
            cur = lv[i]
            for L in range(lo, hi+1):
                if L == cur: continue
                lv[i] = L
                c = levels_cost(p, lv, cm)[0]
                if c < best - 1e-9: best = c; cur = L; improved = True
                else: lv[i] = cur
            lv[i] = cur
        # compact empty levels
        u = sorted(set(lv)); r = {v: k for k, v in enumerate(u)}; lv = [r[v] for v in lv]
        if not improved: break
    return lv
D = __import__('os').environ.get('DUMPS', '/tmp/s603')
for m in ['yolo11n-face', 'yolov8n-seg']:
    for seg, order in parse(f'{D}/{m}.order', f'{D}/{m}.times'):
        p = prog(order); P = preds(p)
        g = greedy(p, P); lvg = [0]*len(p)
        for k, b in enumerate(g):
            for i in b: lvg[i] = k
        print(m, 'greedy', levels_cost(p, lvg), 'asap', levels_cost(p, asap(p, P)))
        ls = local(p, P, lvg)
        print(m, 'local', levels_cost(p, ls), 'serial', round(sum(l['w'] for l in p),1))
