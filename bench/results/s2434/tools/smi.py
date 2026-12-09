import csv,sys
# prints mean sm clock / temp / power for util>=90 samples, split into first block (closed) and blocks after an idle gap
r=[x for x in csv.reader(open(sys.argv[1]))][1:]
blocks=[];cur=[];idle=0
for x in r:
    try: u=float(x[4].split()[0]); sm=float(x[1].split()[0]); w=float(x[2].split()[0]); t=float(x[3])
    except: continue
    if u>=50 and w>200: cur.append((sm,t,w)); idle=0
    else:
        idle+=1
        if idle>=3 and cur: blocks.append(cur); cur=[]
if cur: blocks.append(cur)
for b in blocks:
    n=len(b); print('  %3d samples sm %4.0f temp %4.1f W %5.1f'%(n,sum(a[0] for a in b)/n,sum(a[1] for a in b)/n,sum(a[2] for a in b)/n))
