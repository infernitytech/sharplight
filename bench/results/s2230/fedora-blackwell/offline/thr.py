import re,sys
pat=re.compile(r"\[sched\].*? decode +(\d+) active +(\d+).* share ([0-9.]+) load ([0-9.]+)")
for th in [3.6,3.8,4.0,4.2]:
  out=[]
  for fn in sys.argv[1:]:
    segs=[];cur=[]
    for line in open(fn,errors='replace'):
      if '[sched]' not in line: continue
      m=pat.search(line)
      if not m:
        if re.search(r"decode +0 ",line):
          if cur: segs.append(cur)
          cur=[]
        continue
      cur.append((int(m[2]),float(m[3]),float(m[4]),' P' in line))
    if cur: segs.append(cur)
    for seg in segs:
      if len(seg)<1500: continue
      on=True; st=0; pr=0; prs=0
      for i,(a,sh,ld,p) in enumerate(seg):
        if i<256: continue
        if sh>0.06 or ld>th: on=False
        elif sh<0.05 and ld<max(th/2,th-0.4): on=True
        st+=not on
      out.append(f"{fn.split('/')[-1][8:14]}/{max(x[0] for x in seg)}:{st/(len(seg)-256):.2f}")
  print(th," ".join(out))
