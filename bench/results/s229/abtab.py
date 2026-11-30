import re,collections
d=collections.defaultdict(list)
for l in open(__import__("sys").argv[1]):
    m=re.match(r'(\S+) T=(\d+) (\S+) (\S+) r\d state=([\d.]*) prep=([\d.]*) qk=\S* segpass=([\d.]*) segfix=([\d.]*) \| best \d+ ms = ([\d.]+)',l)
    if m and m[5]: d[m[1],m[3],int(m[2]),m[4]].append([float(m[5]),float(m[6]),float(m[7] or 0)+float(m[8] or 0),float(m[9])])
for k in sorted({x[:3] for x in d}):
    r=[]
    for b in('main','new'):
        v=d[k+(b,)]; r.append((min(x[0] for x in v),min(x[1] for x in v),min(x[2] for x in v),max(x[3] for x in v)))
    f=lambda i:f"{r[0][i]:.0f} → {r[1][i]:.0f}"
    print('|',*k,'|',f(0),'| seg',f(2),'| prep',f(1),'|',f(3),'| %+.1f%%'%((r[1][3]/r[0][3]-1)*100))
