import json,sys,re
# usage: profile_cmp.py A.txt B.txt  — per kernel row (the "+scaled out" label suffix ignored), A ms, B ms, difference
def load(f):
    for line in open(f):
        if line.startswith('RESULT'):
            r=json.loads(line[7:]); d={}
            for l in r['profile'].split('\n')[1:]:
                m=re.match(r'\s*([\d.]+) ms\s+[\d.]+%\s+(\d+)x\s+min\s+([\d.]+) us\s+(.*)',l)
                if m: d[m.group(4).replace(' +scaled out','').replace(' scaled out only','')]=(float(m.group(1)),int(m.group(2)),float(m.group(3)))
            return d,r['profile'].split('\n')[0]
(a,ha),(b,hb)=load(sys.argv[1]),load(sys.argv[2]); print(ha,'|',hb)
for k in sorted(set(a)|set(b),key=lambda k:-max(a.get(k,(0,))[0],b.get(k,(0,))[0])):
    x=a.get(k,(0,0,0)); y=b.get(k,(0,0,0))
    if abs(y[0]-x[0])>=0.005: print(f"{x[0]:.3f} {y[0]:.3f} {y[0]-x[0]:+.3f}  {k}")
