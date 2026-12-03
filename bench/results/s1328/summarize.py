# #1328: mean of the per-run median wall ms per (provider, mixed entry, config, toggle) over the rounds of run.sh; tok/s = step rows / ms.
import re,glob,collections,sys
d=collections.defaultdict(list)
for f in glob.glob(sys.argv[1]+'/*.txt'):
    p,cfg,pr,r,_=f.split('/')[-1].split('.')
    for line in open(f):
        m=re.match(r'\| (\d+) \| (\d+) \(1\) \| [\d.]+ \| \d+ / \d+ \| ([\d.]+) / ([\d.]+), ([\d.]+);',line)
        if m: d[(p,m[1]+'+'+m[2],cfg,pr)].append(float(m[4]))  # median wall ms
for p in ['cuda','vulkan']:
  print(p)
  for e in ['0+512','0+2048','8+512','16+2048']:
    rows=int(e.split('+')[1])+int(e.split('+')[0])
    out=[]
    for cfg in ['text','mmproj','media']:
      a=d[(p,e,cfg,'prune0')]; b=d[(p,e,cfg,'prune1')]
      ma=sum(a)/len(a); mb=sum(b)/len(b)
      out.append(f"{cfg}: {ma:.2f}->{mb:.2f} ms ({rows/ma*1000:,.0f}->{rows/mb*1000:,.0f} tok/s, {ma/mb:.2f}x) spread {max(a)-min(a):.2f}/{max(b)-min(b):.2f}")
    print(' ',e,' | '.join(out))
