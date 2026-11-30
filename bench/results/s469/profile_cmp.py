import json,sys,re
def load(f):
    for line in open(f):
        if line.startswith('RESULT'):
            r=json.loads(line[7:]); d={}
            for l in r['profile'].split('\n')[1:]:
                m=re.match(r'\s*([\d.]+) ms\s+[\d.]+%\s+(\d+)x\s+min\s+([\d.]+) us\s+(.*)',l)
                if m: d[m.group(4)]=(float(m.group(1)),int(m.group(2)),float(m.group(3)))
            return d,r['profile'].split('\n')[0]
a,ha=load(sys.argv[1]); b,hb=load(sys.argv[2]); print(ha,'|',hb)
keys=sorted(set(a)|set(b),key=lambda k:-max(a.get(k,(0,))[0],b.get(k,(0,))[0]))
for k in keys:
    x=a.get(k,(0,0,0)); y=b.get(k,(0,0,0))
    if 'conv' in k: print(f"{x[0]:.3f} {y[0]:.3f}  min {x[2]:5.1f} {y[2]:5.1f}  {k}")
