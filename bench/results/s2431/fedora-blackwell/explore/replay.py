import gzip,re,sys
d=1023/1024
S=W=0;n=0
rx=re.compile(r'P(\d+)@(\d+)\+(\d+)/(\d+)')
out=[]
for line in gzip.open(sys.argv[1],'rt'):
    if not line.startswith('[sched]') or ' rows ' not in line: continue
    f=line.split()
    rows=int(f[4]); dec=int(f[6])
    if dec<=0:
        S=W=0;n=0;continue
    fr=sum(int(m.group(3))/int(m.group(4)) for m in rx.finditer(line))
    p=min(1.0,fr) if rows>dec else 0
    S=d*S+(1-d)*p; W=d*W+(1-d); n+=1
    m=re.search(r'share ([\d.]+) load ([\d.]+)',line)
    out.append((n,S/W, m.group(1) if m else '', m.group(2) if m else '', 'S' if 'stopped' in line else '-'))
for o in out[::50]: print('%5d new %.3f old %s load %s %s'%o)
