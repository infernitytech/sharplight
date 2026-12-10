import sys, numpy as np
T=int(sys.argv[3]); runs=int(sys.argv[4]); HV=int(sys.argv[5]) if len(sys.argv)>5 else 48; DV=int(sys.argv[6]) if len(sys.argv)>6 else 128; DK=DV
def load(f):
    b=np.fromfile(f, dtype=np.uint8)
    on=T*HV*DV
    o=np.frombuffer(b[:on*2].tobytes(), dtype=np.uint16).astype(np.uint32)<<16
    o=o.view(np.float32)
    s=np.frombuffer(b[on*2:].tobytes(), dtype=np.float32)
    return o,s
a,sa=load(sys.argv[1]); b,sb=load(sys.argv[2])
for name,x,y in (("o",a,b),("state",sa,sb)):
    d=np.abs(x.astype(np.float64)-y)
    print(f"{name}: differ {np.count_nonzero(x!=y)}/{x.size}, max abs {d.max():.3g}, rel rms {np.sqrt((d**2).mean()/((y.astype(np.float64)**2).mean())):.3g}, max|ref| {np.abs(y).max():.3g}")
