import gzip,re,sys
# usage: p99.py log first last  -> weighted step-time percentiles (weight = decode rows) between the first step of P<first> and the first step of P<last+1>
fn,a,b=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
op=gzip.open if fn.endswith('.gz') else open
rx=re.compile(r'P(\d+)@(\d+)\+(\d+)/(\d+)')
on=False; g=[]; steps=[]
for line in op(fn,'rt'):
    if not line.startswith('[sched]') or ' rows ' not in line: continue
    ids=[int(m.group(1)) for m in rx.finditer(line)]
    if not on and a in ids: on=True
    if on and any(i>b for i in ids) : break
    if not on: continue
    f=line.split(); t=float(f[1]); dec=int(f[6]); rows=int(f[4])
    g += [t]*dec
    steps.append((t,dec,rows,line.strip()))
g.sort(); n=len(g)
pc=lambda p: g[min(n-1,int(p*n))]
print('gaps',n,'p50 %.1f p90 %.1f p95 %.1f p99 %.1f max %.1f'%(pc(.5),pc(.9),pc(.95),pc(.99),g[-1]))
if len(sys.argv)>4:
    thr=pc(.99)
    big=[s for s in steps if s[0]>=thr*0.8 and s[1]>0]
    print('steps >= 0.8*p99:',len(big),'gaps',sum(s[1] for s in big))
    for s in big[:int(sys.argv[4])]: print(s[3][:200])
