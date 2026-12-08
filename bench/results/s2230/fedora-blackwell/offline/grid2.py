import re, statistics, sys, math
pat = re.compile(r"\[sched\] +([0-9.]+) ms rows +(\d+) decode +(\d+) active +(\d+)(.*)")
DEC=[1023/1024, 2047/2048, 511/512]
res={}
for fn in sys.argv[1:]:
    segs, cur, alls = [], [], []
    for line in open(fn, errors="replace"):
        m = pat.search(line)
        if not m: continue
        ms, dec, rest = float(m[1]), int(m[3]), m[5]
        ps = re.findall(r" P(\d+)@(\d+)\+(\d+)/(\d+)", rest)
        x=dict(ms=ms, dec=dec, np=len(ps), prow=sum(int(p[2]) for p in ps), new=[int(p[3]) for p in ps if p[1]=='0'], split=" split" in rest, wait=int(m[4])-dec-len(ps))
        alls.append(x)
        if dec == 0:
            if cur: segs.append(cur)
            cur = []; continue
        cur.append(x)
    if cur: segs.append(cur)
    dms = statistics.median(x['ms'] for x in alls if x['np']==0 and 1<=x['dec']<=20)
    whole = statistics.median(x['ms'] for x in alls if x['np']==1 and 990<=x['prow']<=1010 and not x['split'] and 1<=x['dec']<=20)
    ex = whole - dms
    name=fn.split('/')[-1].split('.')[0]
    for seg in segs:
        if len(seg) < 1500: continue
        load = 16 if max(x['dec'] for x in seg) <= 16 else 64
        for D in DEC:
            a=dict(n=0,t=0,c=0,d=0,w=0,q=0)
            sig={k:[] for k in ['share','rho','N','share*rho','N*rho','share*N','rho2','q']}
            for i,x in enumerate(seg):
                for k in a: a[k]*=D
                a['n'] += len(x['new']); a['t'] += x['ms']; a['c'] += ex*sum(x['new'])/1000; a['d'] += x['dec']; a['w'] += 1
                a['q'] += 1 if (x['np']>1 or (x['np']>0 and x['wait']>0)) else 0
                if i>=256:
                    share=a['n']/a['w']; rho=a['c']/a['t']; N=a['d']/a['w']
                    for k,v in [('share',share),('rho',rho),('N',N),('share*rho',share*rho),('N*rho',N*rho),('share*N',share*N),('rho2',rho*rho),('q',a['q']/a['w'])]:
                        sig[k].append(v)
            for k,v in sig.items():
                q=statistics.quantiles(v,n=20)
                res.setdefault((D,k,load),[]).append((name,v))

for D in DEC:
    for k in ['share','rho','N','share*rho','N*rho','share*N','rho2','q']:
        th=max(statistics.quantiles(v,n=50)[48] for _,v in res[(D,k,16)])
        f=[(n[7:13], sum(x<=th for x in v)/len(v)) for n,v in res[(D,k,64)]]
        print(f"decay {1/(1-D):5.0f} {k:10} th(16 p98) {th:.4f} 64 split frac " + " ".join(f"{a}:{b:.2f}" for a,b in f))
