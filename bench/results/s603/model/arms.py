import sys, glob; sys.path.insert(0, __import__('os').path.dirname(__file__)); from sched import *
D = __import__('os').environ.get('DUMPS', '/tmp/s603')
for m in ['yolo11n-face', 'yolov8n-seg']:
    W = collections.defaultdict(list)
    for f in glob.glob(f'{D}/{m}*.times'):
        for l in open(f): s,i,u = l.split(); W[int(i)].append(float(u))
    for arm in ['a589', '', 'direct', 'fallback']:
        f = f'{D}/{m}{"." + arm if arm else ""}.order'
        for seg, order in parse(f, f'{D}/{m}.times'):
            for l in order: l['w'] = min(W[l['idx']])
            bs = batches_of(order)
            print(m, arm or 'main', len(bs), 'multi', sum(len(b)>1 for b in bs), 'summax', round(cost(bs,0,0),1), '+1/multi', round(cost(bs,1,0),1), 'sum-of-batch-sums', round(sum(sum(l['w'] for l in b) for b in bs),1))
