import re,sys
def load(f):
    d={};sec=None
    for l in open(f):
        if l.startswith('--- profile'): sec=l.strip(); continue
        if l.startswith('profile scale') : sec=None
        m=re.match(r'\s+([\d.]+) ms\s+[\d.]+%\s+(\d+)x\s+min\s+([\d.]+) us\s+(.*?) T=',l)
        if m and sec: d[m.group(4)]=(float(m.group(1))*1000/int(m.group(2)),float(m.group(3)),float(m.group(1)))
    return d
b,n=load(sys.argv[1]),load(sys.argv[2])
tb=sum(v[2] for v in b.values()); tn=sum(v[2] for v in n.values())
print(f"total ms base {tb:.2f} new {tn:.2f}")
for k in sorted(b,key=lambda k:-b[k][2]):
    if k in n:
        x,y=b[k],n[k]
        if abs(y[0]-x[0])>0.15 or x[2]>tb*0.01: print(f"{x[0]:8.2f} {y[0]:8.2f} {y[0]-x[0]:+6.2f} | min {x[1]:6.1f} {y[1]:6.1f} | {k[:110]}")
