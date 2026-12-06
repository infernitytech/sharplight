import re,sys
txt=open(sys.argv[1]).read(); a,b=sys.argv[2],sys.argv[3]
blocks=re.split(r'--- profile mixed ',txt)[1:]
res={}
for bl in blocks:
    name=bl.split()[0]; d={}
    for l in bl.splitlines():
        m=re.search(r'([\d.]+) ms\s+[\d.]+%\s+(\d+)x\s+min\s+([\d.]+) us\s+(.*) T=\d+,U=17',l)
        if m: d[m.group(4)]=d.get(m.group(4),0)+float(m.group(1))/10
    res[name]=d
A,B=res[a],res[b]
print('%.2f %.2f'%(sum(A.values()),sum(B.values())))
for k in sorted(set(A)|set(B),key=lambda k:-abs(B.get(k,0)-A.get(k,0)))[:int(sys.argv[4]) if len(sys.argv)>4 else 14]: print('  %7.3f %7.3f %+7.3f  %s'%(A.get(k,0),B.get(k,0),B.get(k,0)-A.get(k,0),k[:110]))
