import sys,re,collections
lines=open(sys.argv[1]).read().split('PROFTOTAL')
g=lines[-2].strip().splitlines()  # last full graph
d=collections.defaultdict(lambda:[0.0,0])
for l in g:
    m=re.match(r'PROF\s+([\d.]+) ms nf=(\d+) ops=(\S*) name=(\S*) a=(\S+) b=(\S+)',l)
    if not m: continue
    ms=float(m[1]); ops=m[3]; name=re.sub(r"-\d+","",re.sub(r"node_\d+","node",m[4])); a=m[5]; b=m[6]
    if ops.startswith('MUL_MAT') : k=f'{ops} {name} {a.split("[")[0]} [{a.split("[")[1].split(",")[0]}->{a.split(",")[1]}]'
    else: k=f'{ops} {name}'
    d[k][0]+=ms; d[k][1]+=1
tot=sum(v[0] for v in d.values()); print(f'total {tot:.1f}')
for k,v in sorted(d.items(),key=lambda x:-x[1][0])[:int(sys.argv[2]) if len(sys.argv)>2 else 50]: print(f'{v[0]:9.2f} ms {v[1]:4d}x  {k}')
