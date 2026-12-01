import sys, glob; sys.path.insert(0, __import__('os').path.dirname(__file__)); from sched import *
def dag_makespan(p, P, order, lanes=4, gap=0.0):
    fin = {}; free = [0.0]*lanes; last = [None]*lanes
    for i in order:
        ready = max((fin[a] for a in P[i]), default=0.0)
        # prefer the lane whose last launch is a predecessor finishing last, else earliest free lane
        best = min(range(lanes), key=lambda s: (max(free[s], ready), s))
        start = max(free[best], ready) + gap
        fin[i] = start + p[i]['w']; free[best] = fin[i]; last[best] = i
    return max(fin.values())
D = __import__('os').environ.get('DUMPS', '/tmp/s603')
for m in ['yolo11n-face', 'yolov8n-seg']:
    W = collections.defaultdict(list)
    for f in glob.glob(f'{D}/{m}*.times'):
        for l in open(f): s,i,u = l.split(); W[int(i)].append(float(u))
    for arm in ['a589', '', 'direct', 'fallback']:
        f = f'{D}/{m}{"." + arm if arm else ""}.order'
        for seg, order in parse(f, f'{D}/{m}.times'):
            for l in order: l['w'] = min(W[l['idx']])
            p = prog(order); P = preds(p)
            g = greedy(p, P); flat = [i for b in g for i in b]
            bs = [[p[i] for i in b] for b in g]
            print(m, arm or 'main', 'batches', round(cost(bs,0,0),1), 'dag4', round(dag_makespan(p,P,flat),1), 'dag4 prog', round(dag_makespan(p,P,range(len(p))),1), 'cp', round(max(bottom(p,P,lambda i:p[i]['w'])),1))
