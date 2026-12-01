"""Per-launch minima of two profiles, summed over a conv and its split reduction: cmp.py A B (µs per launch, largest difference first)."""
import sys, re, collections
def load(f):
    d, n = collections.defaultdict(float), {}
    for l in open(f):
        m = re.match(r"\s*[\d.]+ ms\s+[\d.]+%\s+(\d+)x\s+min\s+([\d.]+) us\s+(.*)", l)
        if m:
            k = re.sub(r" (gemm conv_gemm|conv_gemm|reduce conv_splitk_reduce) T=1", "", m[3])
            d[k] += float(m[2]); n[k] = max(n.get(k, 0), int(m[1]) // 3)
    return d, n
a, n = load(sys.argv[1]); b, _ = load(sys.argv[2])
for k in sorted(a, key=lambda k: -abs(a[k] - b.get(k, 0)) * n[k])[:22]:
    print(f"{n[k]:3}x {a[k]:9.1f} {b.get(k, 0):9.1f} {100 * (a[k] / max(b.get(k, 0), 1e-3) - 1):+7.1f} %  total {(a[k] - b.get(k, 0)) * n[k]:+9.1f}  {k}")
