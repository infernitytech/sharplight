import re, statistics, sys
pat = re.compile(r"\[sched\] +([0-9.]+) ms rows +(\d+) decode +(\d+) active +(\d+)(.*)")
D=1023/1024
LS,LR=float(sys.argv[1]),float(sys.argv[2])
for fn in sys.argv[3:]:
    segs, cur, alls = [], [], []
    for line in open(fn, errors="replace"):
        m = pat.search(line)
        if not m: continue
        ms, dec, rest = float(m[1]), int(m[3]), m[5]
        ps = re.findall(r" P(\d+)@(\d+)\+(\d+)/(\d+)", rest)
        s = re.search(r" share ([0-9.]+)", rest)
        x=dict(ms=ms, dec=dec, np=len(ps), prow=sum(int(p[2]) for p in ps), new=[int(p[3]) for p in ps if p[1]=='0'], split=" split" in rest, share=float(s[1]) if s else 0)
        alls.append(x)
        if dec == 0:
            if cur: segs.append(cur)
            cur = []; continue
        cur.append(x)
    if cur: segs.append(cur)
    dms = statistics.median(x['ms'] for x in alls if x['np']==0 and 1<=x['dec']<=20)
    whole = statistics.median(x['ms'] for x in alls if x['np']==1 and 990<=x['prow']<=1010 and not x['split'] and 1<=x['dec']<=20)
    ex = whole - dms
    out=[]
    for seg in segs:
        if len(seg) < 1500: continue
        c=t=d=w=0; on=True; st=0; newon=0; newall=0
        for i,x in enumerate(seg):
            c=D*c+ex*sum(x['new'])/1000; t=D*t+x['ms']; d=D*d+x['dec']; w=D*w+1
            if i<256: newall+=len(x['new']); continue
            L=(c/t)*(d/w); sh=x['share']
            if sh>0.06 or L>LS: on=False
            elif sh<0.05 and L<LR: on=True
            st+= not on; newall+=len(x['new']); newon+=len(x['new'])*on
        out.append(f"{len(seg)}: stopped {st/(len(seg)-256):.2f} prompts split {newon}/{newall}")
    print(fn.split('/')[-1].split('.')[0][8:], " | ".join(out))
