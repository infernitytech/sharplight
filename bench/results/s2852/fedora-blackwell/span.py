# #2852: per prompt of a [sched] trace's last phase (after the last step with >= 50 decode rows): decode rows when its first chunk ran and the summed
# step times from its first chunk to its last ("prompt span"), medians by decode rows. usage: span.py <server.log.gz>
import re,sys,gzip,numpy as np,collections
L=[l for l in gzip.open(sys.argv[1],'rt',errors='replace') if l.startswith('[sched]')]
rows=[]
for l in L:
    m=re.match(r'\[sched\]\s+([\d.]+) ms rows\s+(\d+) decode\s+(\d+)',l)
    if m: rows.append((float(m[1]),int(m[2]),int(m[3]),l))
last=max(i for i,r in enumerate(rows) if r[2]>=50); ph=rows[last+1:]
span=collections.defaultdict(lambda:[None,0.0,0,0])  # first idx, time, D at start, steps
t=0
for i,(ms,rw,d,l) in enumerate(ph):
    for m in re.finditer(r' P(\d+)@(\d+)\+(\d+)/(\d+)',l):
        p,pos,n,tot=map(int,m.groups())
        s=span[p]
        if s[0] is None: s[0]=i; s[2]=d
        s[3]+=1
        if pos+n>=tot: s[1]=sum(r[0] for r in ph[s[0]:i+1])
by=collections.defaultdict(list)
for p,(i0,tm,d,k) in span.items():
    if tm>0: by[min(d//6*6,36)].append(tm)
for k in sorted(by): print('D>=%d n %d prompt span median %.0f'%(k,len(by[k]),np.median(by[k])))
allv=[v for x in by.values() for v in x]; print('all median %.0f'%np.median(allv))
