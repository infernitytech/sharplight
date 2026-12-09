import re,sys,gzip,numpy as np,collections
import gzip
L=[l for l in (gzip.open(sys.argv[1],'rt',errors='replace') if sys.argv[1].endswith('.gz') else open(sys.argv[1],errors='replace')) if l.startswith('[sched]')]
rows=[]
for l in L:
    m=re.match(r'\[sched\]\s+([\d.]+) ms rows\s+(\d+) decode\s+(\d+)',l)
    if m: rows.append((float(m[1]),int(m[2]),int(m[3]),len(re.findall(r' P\d+@',l))))
last=max(i for i,r in enumerate(rows) if r[2]>=50); ph=[r for r in rows[last+1:] if r[2]>0 and r[3]>0]
tiles=collections.defaultdict(list)
for ms,rw,d,np_ in ph: tiles[(np_, (rw+127)//128)].append(ms)
for k in sorted(tiles): v=tiles[k]; print(k,'n',len(v),'median %.1f'%np.median(v))
