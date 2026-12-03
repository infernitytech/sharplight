import sys, numpy as np
a, b, vocab, seq = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
A = np.memmap(a, dtype=np.float16, mode='r').reshape(-1, vocab)
B = np.memmap(b, dtype=np.float16, mode='r').reshape(-1, vocab)
rows = min(len(A), len(B))
kls, same, dmax = [], [], 0.0
for s in range(0, rows, 256):
    x = A[s:s+256].astype(np.float64); y = B[s:s+256].astype(np.float64)
    la = x - x.max(1, keepdims=True); la -= np.log(np.exp(la).sum(1, keepdims=True))
    lb = y - y.max(1, keepdims=True); lb -= np.log(np.exp(lb).sum(1, keepdims=True))
    kls.append((np.exp(la) * (la - lb)).sum(1)); same.append(x.argmax(1) == y.argmax(1))
    dmax = max(dmax, float(np.abs(x - y).max()))
kl = np.concatenate(kls); sm = np.concatenate(same)
print(f"{rows} rows: KL mean {kl.mean():.3e} max {kl.max():.3e}, top-1 {sm.mean()*100:.2f} %, max|dlogit| {dmax:.3f}")
q = len(kl) // 4
for i in range(4):
    print(f"  rows {i*q}-{(i+1)*q}: KL mean {kl[i*q:(i+1)*q].mean():.3e}, top-1 {sm[i*q:(i+1)*q].mean()*100:.2f} %")
