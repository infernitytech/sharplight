import re,sys,collections
sec=None; agg=collections.defaultdict(lambda:[0.0,0]); tot={}
for line in open(sys.argv[1]):
    m=re.match(r'--- (\w+) .*profile',line)
    if m: sec=m.group(1); continue
    m=re.match(r'GPU time ([\d.]+)',line)
    if m and sec: tot[sec]=float(m.group(1)); continue
    m=re.match(r'\s+([\d.]+) ms\s+[\d.]+%\s+(\d+)x\s+min\s+[\d.]+ us\s+(.*)',line)
    if m and sec:
        name=re.sub(r"(layers\.\d+\.|matmul_\d+|mul_\d+|add_\d+|_\d+\b)","L",m.group(3)); name=re.sub(r' T=.*','',name)
        a=agg[(sec,name)]; a[0]+=float(m.group(1)); a[1]+=int(m.group(2))
for s in tot:
    print(f"== {s} total {tot[s]:.1f} ms")
    items=sorted([(v[0],k[1],v[1]) for k,v in agg.items() if k[0]==s],reverse=True)
    acc=0
    for ms,n,c in items[:int(sys.argv[2]) if len(sys.argv)>2 else 25]:
        acc+=ms; print(f"{ms:9.1f} {100*ms/tot[s]:5.1f}% {c:5d}x  {n}")
    print(f"listed {acc:.1f}")
