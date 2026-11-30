import re,sys,statistics as st
d={}
for line in open(sys.argv[1]):
    m=re.match(r'byhead=(\d) Attention T=1\s+past=(\d+)\s+(layers=\d+|heads=\S+)\s+(?:16/8x128\s+)?([\d.]+) us',line)
    if not m: continue
    k=(m.group(3) if m.group(3).startswith('layers') else 'hot', int(m.group(2)))
    d.setdefault(k,{}).setdefault(m.group(1),[]).append(float(m.group(4)))
for k in sorted(d):
    h=d[k].get('1',[]); p=d[k].get('0',[])
    if h and p: print(f"{k[0]:10} past {k[1]:5}  by-head {st.median(h):8.1f}  by-position {st.median(p):8.1f}  {st.median(h)/st.median(p):.2f}x   ({' '.join(map(str,h))} | {' '.join(map(str,p))})")
