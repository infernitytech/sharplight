# usage: sum.py <dir> : GPU min ms per label / batch; per arm best-of-rounds against off's best / the median over rounds of arm / off (same round), percent.
import sys,re,glob,collections,statistics as st
d=collections.defaultdict(dict)
for f in glob.glob(sys.argv[1]+'/*-r*.txt'):
    m=re.match(r'.*/(.+)-([A-Z+a-z0-9]+)-r(\d+)\.txt',f)
    for l in open(f):
        c=[x.strip() for x in l.split('|')]
        if len(c)>4 and c[1].isdigit():
            g=float(re.search(r', ([\d.]+);',c[4]).group(1)); w=float(c[4].split(' / ')[1].split(',')[0])
            d[(m[1],int(c[1]))].setdefault(m[2],{})[int(m[3])]=(g,w)
arms=sorted({a for v in d.values() for a in v}-{'off'})
print('label batch off_gpu',*arms,'(gpu delta %: best-of-rounds / median of per-round [min..max])')
for k in sorted(d):
    o=d[k].get('off',{})
    if not o: continue
    out=[]
    for a in arms:
        r=[100*(d[k][a][i][0]/o[i][0]-1) for i in o if i in d[k].get(a,{})]
        best=100*(min(x[0] for x in d[k][a].values())/min(x[0] for x in o.values())-1) if d[k].get(a) else 0
        out.append(f'{a}:{best:+.1f}/{st.median(r):+.1f}[{min(r):+.1f}..{max(r):+.1f}]' if r else '-')
    print(k[0],k[1],f'{st.median(x[0] for x in o.values()):.3f}',*out)
