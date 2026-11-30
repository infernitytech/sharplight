import re,sys,collections
d=collections.defaultdict(list)
for f in sys.argv[1:]:
    for l in open(f):
        m=re.match(r'(\S+) T=(\d+) (\S+) (\S+) REG=(\d).*?state=([\d.]*) prep=([\d.]*)',l)
        if m and m[6]: d[(m[1],m[3],m[4]+('' if m[3]=='cuda' else ' reg' if m[5]=='1' else ' staged'),int(m[2]))].append(float(m[6]))
keys=sorted({k[:3] for k in d})
for k in keys: print(*k,*['%s/%s'%(min(v),max(v)) if (v:=d.get(k+(t,))) else '-' for t in (512,2048,4096,8192)])
