import re,collections,sys
d=collections.defaultdict(dict); arms=[]
for f in sys.argv[1:]:
  for l in open(f):
    m=re.match(r'(\S+) BENCH matmul \S+ T=(\d+) (\S+)\s+([\d.]+) ms',l)
    if m:
        d[(int(m[2]),m[3])][m[1]]=float(m[4])
        if m[1] not in arms: arms.append(m[1])
print('rows shape '+' '.join(arms))
for k in sorted(d): print(k[0],k[1],' '.join('%.3f'%d[k].get(a,0) for a in arms))
