import sys, re, collections
def parse(order, times):
    w = {}
    for l in open(times):
        seg, i, us = l.split(); w[(int(seg), int(i))] = float(us)
    segs = []; cur = None
    for l in open(order):
        if l.startswith('#'):
            seg = int(l.split()[2]); cur = (seg, []); segs.append(cur); continue
        bar = l[0] == '|'
        parts = l[2:].rstrip('\n').split(' ', 5)
        idx = int(parts[0]); grid = parts[1]; entry = parts[2]; g = parts[3][2:]
        rest = parts[4] + ' ' + parts[5]
        m = re.match(r'R=(.*?) W=(.*?) N=(.*)', rest)
        def rr(s):
            out = []
            for x in s.split(',') if s else []:
                mm = re.match(r'(.*)\[(\d+)-(\d+)\)$', x); out.append((mm.group(1), int(mm.group(2)), int(mm.group(3))))
            return out
        cur[1].append(dict(idx=idx, bar=bar, grid=grid, entry=entry, g=None if g == '-' else g, R=rr(m.group(1)), W=rr(m.group(2)), name=m.group(3), w=w.get((seg, idx), 0.0)))
    return segs
def ov(a, b): return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]
def conflict(a, b):  # a earlier
    for x in a['W']:
        for y in b['R']:
            if ov(x, y): return True
        for y in b['W']:
            if ov(x, y) and (a['g'] is None or a['g'] != b['g']): return True
    for x in a['R']:
        for y in b['W']:
            if ov(x, y): return True
    return False
def batches_of(order):
    bs = []
    for i, l in enumerate(order):
        if i == 0 or l['bar']: bs.append([])
        bs[-1].append(l)
    return bs
def cost(bs, cm=1.0, cs=0.0):
    return sum(max(l['w'] for l in b) + (cm if len(b) > 1 else cs) for b in bs)
