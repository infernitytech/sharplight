# weighted (per decoding stream) step-time distribution of the last phase in a [sched] trace (after the last 0-decode wave)
import re,sys,gzip,numpy as np
L=[l for l in (gzip.open(sys.argv[1],'rt',errors='replace') if sys.argv[1].endswith('.gz') else open(sys.argv[1],errors='replace')) if l.startswith('[sched]')]
rows=[]
for l in L:
    m=re.match(r'\[sched\]\s+([\d.]+) ms rows\s+(\d+) decode\s+(\d+)',l)
    if m: rows.append((float(m[1]),int(m[2]),int(m[3]),' P' in l,'split' in l))
# poisson phase: last segment after the closed loop: find last index where decode>=50 (closed c64), start after it
last=max(i for i,r in enumerate(rows) if r[2]>=50)
ph=rows[last+1:]
ms=np.array([r[0] for r in ph]); d=np.array([r[2] for r in ph]); p=np.array([r[3] for r in ph])
m=d>0
w=np.repeat(ms[m],d[m])
print(sys.argv[1].split('/')[-2],'steps',m.sum(),'prompt steps',(p&m).sum(),'weighted p50/95/99/99.5', np.percentile(w,[50,95,99,99.5]).round(1),
      'share of gaps >109: %.2f%%'%(100*(w>109).mean()), 'mean dec %.1f'%d[m].mean())
