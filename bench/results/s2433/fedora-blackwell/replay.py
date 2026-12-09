# #2433: replays a Poisson phase of a [sched] trace (lines a..b) with its whole-prompt warm-up steps as two 70 ms halves and its spilled halves (> 512 rows) as 4-tile steps (72 ms): the stream-weighted p95 / p99 / p99.5 of each.
# usage: replay.py <sched lines> <a> <b>   (s2432 base: 2431 4018)
import re,sys,numpy as np
L=[l.rstrip() for l in open(sys.argv[1]) if l.startswith('[sched]')]
a,b=int(sys.argv[2]),int(sys.argv[3])
rows=[]
for l in L[a:b]:
    m=re.match(r'\[sched\]\s+([\d.]+) ms rows\s+(\d+) decode\s+(\d+)',l); rows.append((float(m[1]),int(m[2]),int(m[3]),l))
def p(rs):
    ms=np.array([r[0] for r in rs]); d=np.array([r[2] for r in rs]); m=d>0
    w=np.repeat(ms[m],d[m]); return np.percentile(w,[95,99,99.5]).round(1)
print('as is',p(rows))
# whole prompts -> two 70ms halves
r2=[]
for r in rows:
    if '(stopped)' in r[3] and r[1]>900: r2+= [(70,0,r[2],''),(70,0,r[2],'')]
    else: r2.append(r)
print('warmup halves',p(r2))
r3=[(min(r[0],72) if ('split' in r[3] and r[1]>512) else r[0],)+r[1:] for r in r2]
print('+no spill',p(r3))
