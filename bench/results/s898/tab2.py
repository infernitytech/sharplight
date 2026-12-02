# tab2.py <files> -> per (shape, rows): GPU us (from the TFLOP/s column) min over the files per arm; last column = 2nd arm / 1st arm
import re,collections,sys
d=collections.defaultdict(lambda: collections.defaultdict(list)); arms=[]
for f in sys.argv[1:]:
  for l in open(f):
    m=re.match(r'(\S+) BENCH matmul (\S+) T=(\d+) ((\d+)->(\d+))\s+([\d.]+) ms\s+([\d.]+) TFLOP',l)
    if m:
      d[(m[4],int(m[3]))][m[1]].append(2e-9*int(m[3])*int(m[5])*int(m[6])/float(m[8])*1000 if float(m[8])>0 else float(m[7])*1000)
      if m[1] not in arms: arms.append(m[1])
print('shape rows '+' '.join(arms)+'  (us, min of passes)')
for k in sorted(d,key=lambda k:(k[0],k[1])):
  v={a:min(d[k][a]) for a in arms if d[k][a]}
  print(k[0],k[1],' '.join('%6.1f'%v.get(a,0) for a in arms), ' %.2f'%(v[arms[1]]/v[arms[0]]) if len(v)>1 else '')
