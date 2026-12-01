import sys; sys.path.insert(0, __import__('os').path.dirname(__file__)); from sim import *
def prog(order): return sorted(order, key=lambda l: l['idx'])
def preds(p):
    n = len(p); P = [[] for _ in range(n)]
    for j in range(n):
        for i in range(j):
            if conflict(p[i], p[j]): P[j].append(i)
    return P
def greedy(p, P, look=32):
    n = len(p); C = [set(x) for x in P]
    remaining = list(range(n)); out = []
    while remaining:
        taken = []; deferred = []; nxt = []
        for k, pos in enumerate(remaining):
            if len(deferred) >= look: nxt += remaining[k:]; break
            if not taken or not any(t in C[pos] for t in taken) and not any(d in C[pos] for d in deferred): taken.append(pos)
            else: deferred.append(pos); nxt.append(pos)
        out.append(taken); remaining = nxt
    return out
def bottom(p, P, wf):
    n = len(p); S = [[] for _ in range(n)]
    for j in range(n):
        for i in P[j]: S[i].append(j)
    b = [0.0]*n
    for i in reversed(range(n)): b[i] = wf(i) + max((b[s] for s in S[i]), default=0)
    return b
