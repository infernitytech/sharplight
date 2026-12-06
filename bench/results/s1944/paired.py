#!/usr/bin/env python3
"""Paired per-sequence NLL difference of two PplBench logs (#1944): mean ± SE of b - a, PPL of each, sequences where b is worse."""
import math, re, sys

def seqs(path):
    out = {}
    for line in open(path):
        m = re.match(r"sequence (\d+): (\d+) tokens, mean NLL ([0-9.]+)", line)
        if m:
            out[int(m[1])] = (int(m[2]), float(m[3]))
    return out

a, b = seqs(sys.argv[1]), seqs(sys.argv[2])
keys = sorted(set(a) & set(b))
d = [b[k][1] - a[k][1] for k in keys]
n = len(d); mean = sum(d) / n
se = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1) / n)
tok = lambda s: sum(s[k][0] for k in keys)
ppl = lambda s: math.exp(sum(s[k][0] * s[k][1] for k in keys) / tok(s))
print(f"{n} sequences: PPL {ppl(a):.4f} -> {ppl(b):.4f} ({(ppl(b) / ppl(a) - 1) * 100:+.3f} %), paired NLL {mean:+.5f} ± {se:.5f} (SE), worse in {sum(x > 0 for x in d)} / {n}")
