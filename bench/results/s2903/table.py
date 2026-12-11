# #2903: markdown table of bench/s2768_moe A/B lines (Q4D_FMT 61 vs 161; lines "sk=<skew> <check line>\t<result line>"). usage: table.py <file>
import re,collections,sys
d=collections.defaultdict(list); h=collections.defaultdict(set); tc={}
for l in open(sys.argv[1]):
    sk=re.search(r'sk=(\d)',l).group(1); f=re.search(r'FMT=(\d+)',l).group(1); t=int(re.search(r' T=\s*(\d+)',l).group(1))
    k=re.search(r' K=(\d+)',l).group(1); fl=float(re.search(r'flushed min ([\d.]+)',l).group(1)); bb=float(re.search(r'back to back ([\d.]+)',l).group(1))
    tc[(k,t,sk)]=re.search(r'touched=(\d+)',l).group(1)
    d[(k,t,sk,f)].append((fl,bb)); h[(k,t,sk)].add(re.search(r'hash (\w+)',l).group(1))
print("| projection | tokens | skew | touched | flushed min Q4Z_G32 → Q4Z_G32C (µs) | back to back (µs) | y bits equal |")
print("|---|---|---|---|---|---|---|")
for k in ['2048','512']:
  for t in sorted({key[1] for key in tc}):
    for sk in '012':
      if (k,t,sk) not in tc: continue
      a=d[(k,t,sk,'61')]; b=d[(k,t,sk,'161')]
      fa=min(x[0] for x in a); fb=min(x[0] for x in b); ba=min(x[1] for x in a); bbb=min(x[1] for x in b)
      print(f"| {'gate / up' if k=='2048' else 'down'} | {t} | {sk} | {tc[(k,t,sk)]} | {fa:.1f} → {fb:.1f} ({(fb/fa-1)*100:+.1f} %) | {ba:.1f} → {bbb:.1f} ({(bbb/ba-1)*100:+.1f} %) | {'yes' if len(h[(k,t,sk)])==1 else 'NO'} |")
