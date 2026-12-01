import re,collections,sys,itertools
d=collections.defaultdict(dict)
for l in open(sys.argv[1]):
    m=re.match(r'(\d+):(\w)_c(\d)_t(\d)_k(\d)\s+([\d.]+) ms',l)
    if m: d[(m[2],int(m[1]))][(int(m[3]),int(m[4]),int(m[5]))]=float(m[6])
SM=int(sys.argv[2]) if len(sys.argv)>2 else 188
shape={'o':(4096,4096,0),'q':(4096,6144,0),'d':(14336,4096,0),'g':(4096,14336,1)}
TR={0:128,1:128,3:64}; TC={0:256,1:128,3:256}
cd=lambda a,b:-(-a//b)
def pick(s,rows,speed,fix,step=1.0):
    K,N,dual=shape[s]; ks=K//64
    best=[1e30,None];bs=[1e30,None]
    for c in (0,1,3):
        tt=cd(rows,TR[c]); tiles=tt*cd(N,TC[c]//2 if dual else TC[c]); area=TR[c]*TC[c]/speed[c]
        cost=cd(tiles,SM)*area
        if cost<best[0]: best=[cost,c]
        if 2<=tt<=16:
            b=SM-SM%tt; whole=(tiles//b-1)*b if tiles>=2*b else 0; sh=(tiles-whole)*ks
            if sh>=b*8:
                st=whole//b*ks+cd(sh,b)*step+fix
                if st/ks*area<bs[0]: bs=[st/ks*area,c]
    return (bs[1],1) if bs[1] is not None and bs[0]<best[0]*.95 else (best[1],0)
def score(sp,fix,verbose=False,t=1):
    tot=0
    for k in sorted(d):
        c,sk=pick(k[0],k[1],sp,fix)
        # skip rows of 128: single token tile cannot SK
        cand={x:v for x,v in d[k].items() if x[1]==t and not (x[2] and (cd(k[1],TR[x[0]])<2 or cd(k[1],TR[x[0]])>16))}
        b=min(cand.values()); r=d[k][(c,t,sk)]/b; tot+=r-1
        if verbose: print(k,'pick c%dk%d'%(c,sk),'best',min(cand,key=cand.get),'%.3f'%r)
    return tot
old={0:1,1:.94,3:.85}
print('t0 old',score(old,8,t=0),' t1 with old consts',score(old,8))
res=[]
for s1 in (.80,.82,.84,.86,.88,.9,.92,.94):
  for s3 in (.76,.78,.8,.82,.84,.85,.88):
    for f in (0,1,2,3,4,6,8): res.append((score({0:1,1:s1,3:s3},f),s1,s3,f))
res.sort(); print(res[:12])
b=res[0]; score({0:1,1:.84,3:.82},4,True)
for a in ((.84,.82,4),(.84,.82,2),(.94,.85,4),(.94,.85,2),(.88,.85,8),(.84,.82,8)): print(a,score({0:1,1:a[0],3:a[1]},a[2]))
