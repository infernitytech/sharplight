# usage: python3 sass_loop.py <cuobjdump -sass output>: the K loop (backward branch around HMMAs) of a gemm_cm2 cubin as a run-length
# sequence of global loads (LD), HMMAs, decode ops (HADD2/HFMA2/PRMT/I2F/F2FP as "dec"), STS, barriers and branches.
import re,sys,collections
f=sys.argv[1]
ins=[]
for l in open(f):
    m=re.match(r'\s+/\*([0-9a-f]{4,})\*/\s+((?:@!?U?P[T0-9]+\s+)?)([A-Z0-9_.]+)\s*([^;]*);',l)
    if m: ins.append((int(m.group(1),16),m.group(2).strip(),m.group(3),m.group(4)))
# backward branches containing HMMA
for a,p,op,arg in ins:
    if op.startswith('BRA'):
        t=re.search(r'0x([0-9a-f]+)',arg)
        if t and int(t.group(1),16)<a:
            s=int(t.group(1),16)
            body=[x for x in ins if s<=x[0]<=a]
            c=collections.Counter(x[2].split('.')[0] for x in body)
            if c['HMMA']==0: continue
            print(f"loop {s:x}-{a:x}: {len(body)} instrs", {k:c[k] for k in ('LD','LDG','HMMA','HADD2','HFMA2','PRMT','STS','BAR','BRA','LDSM')})
            seq=[]
            for x in body:
                k=x[2].split('.')[0]
                if k in('LD','LDG','HMMA','BAR','STS','BRA') or k in('HADD2','HFMA2','PRMT','I2F','F2FP'):
                    kk={'HADD2':'dec','HFMA2':'dec','PRMT':'dec','I2F':'dec','F2FP':'dec'}.get(k,k)
                    kk=(x[1]+kk) if k=='BRA' else kk
                    if seq and seq[-1][0]==kk: seq[-1][1]+=1
                    else: seq.append([kk,1])
            print(' '.join(f"{k}{n}" for k,n in seq))
