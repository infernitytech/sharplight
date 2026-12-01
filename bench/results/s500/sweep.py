import re,collections,sys
d=collections.defaultdict(dict)
for l in open(sys.argv[1]):
    m=re.match(r'(\d+):(\w)_c(\d)_t(\d)_k(\d)\s+([\d.]+) ms',l)
    if m: d[(m[2],int(m[1]))][f'c{m[3]}t{m[4]}k{m[5]}']=float(m[6])
cols=[f'c{c}t{t}k{k}' for t in (0,1) for c in (0,1,3) for k in (0,1)]
print('shape rows ',*cols)
for k in sorted(d):
    b0=min(v for c,v in d[k].items() if 't0' in c); b1=min(v for c,v in d[k].items() if 't1' in c)
    print(k[0],'%4d'%k[1],*[('%.3f'%d[k].get(c,9)).rjust(6) for c in cols],' best t0 %.3f t1 %.3f %+.1f%%'%(b0,b1,(b1/b0-1)*100), min(d[k],key=d[k].get))
