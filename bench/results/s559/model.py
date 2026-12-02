import math,re,collections,sys
SMS=188
TR={0:128,1:128,3:64}; TC={0:256,1:128,3:256}; SP={0:1.0,1:0.86,3:0.78}
def div(a,b): return -(-a//b)
def full_blocks(tt): return 0 if tt<2 or tt>16 or tt>SMS else SMS-SMS%tt
def whole(t,b): return (t//b-1)*b if t>=2*b else 0
def blocks(t,tt,ks,minsteps,fewer=True):
    f=full_blocks(tt)
    if not fewer or f==0 or (t-whole(t,f))*ks>=f*8: return f
    b=t*ks//minsteps//tt*tt
    return b if b>=2 else 0
def walk(t,tt,ks,sk,minsteps,fix=8,fewer=True):
    if not sk: return div(t,SMS)*ks, SMS
    b=blocks(t,tt,ks,minsteps,fewer)
    if b==0: return math.inf,0
    w=whole(t,b); sh=(t-w)*ks
    ms = minsteps if (fewer and b!=full_blocks(tt)) else 8
    if sh<b*ms: return math.inf,b
    return w//b*ks+div(sh,b)+fix, b
def config(rows,n,k,minsteps,fewer=True,fix=8):
    ks=k//64; best=None; bests=None
    for c in (0,1,3):
        tt=div(rows,TR[c]); t=tt*div(n,TC[c]); area=TR[c]*TC[c]/SP[c]
        cw=div(t,SMS)*area
        if best is None or cw<best[0]: best=(cw,c,t)
        s,b=walk(t,tt,ks,True,minsteps,fix,fewer)
        cs=s/ks*area*ks if s!=math.inf else math.inf  # in step*area units (same scale as cw*ks)
        cs=s*area
        if bests is None or cs<bests[0]: bests=(cs,c,t,b)
    if bests[0] < best[0]*ks*(1-0.05): c,t,b=bests[1],bests[2],bests[3]; return f"c{c} sk b{b} t{t} st{div(t*ks,b)} bpt{b/t:.1f}"
    return f"c{best[1]} tw t{best[2]} st{ks}"
if __name__=='__main__':
    d=collections.defaultdict(dict); arms=[]
    for l in open(sys.argv[1]):
        m=re.match(r'(\S+) BENCH matmul \S+ T=(\d+) (\d+)->(\d+)\s+([\d.]+) ms',l)
        if m:
            arm=m[1]; ms={'m8':8,'old':8}.get(arm, int(arm[1:]) if arm[1:].isdigit() else 8)
            r,k,n=int(m[2]),int(m[3]),int(m[4])
            print(f"{r:4} {k:5}->{n:<5} {arm:4} {float(m[5]):.3f}  {config(r,n,k,ms,arm!='old')}")
