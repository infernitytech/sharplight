# #1253: per-layer mean µs (profile total / launches) of the gated norm, the state pass and prep, and the unprofiled GPU min per step,
# DELTA_OUT_BF16 on (1) / off (0), paired per round. usage: python3 -I bench/results/s1253/parse.py <dir> <prefix> <rounds>
import re, sys, statistics as st
d, pre, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
pat = {'norm': r'RmsNorm\+fused\[Silu', 'rows': r'delta_chunk_rows', 'prep': r'delta_chunk_prep', 'conv': r'conv1d_tokens'}
D = {0: {}, 1: {}}
for r in range(1, n + 1):
    for v in (0, 1):
        t = open(f'{d}/{pre}_bf16{v}_r{r}.txt').read().splitlines()
        g = [x for x in t if re.match(r'^\| 0 \| ', x)][0].split('|')[5].split(',')[1].split(';')[0]
        D[v].setdefault('step ms', []).append(float(g) * 1000)
        for k, p in pat.items():
            l = [x for x in t if re.search(p, x)][0].split()
            D[v].setdefault(k, []).append(float(l[0]) / float(l[3][:-1]) * 1000)
for k in D[0]:
    s = 1e-3 if k == 'step ms' else 1
    a, b = D[0][k], D[1][k]
    diff = [(y - x) * s for x, y in zip(a, b)]
    print(f'{k:8s} off {min(a)*s:.2f}-{max(a)*s:.2f} on {min(b)*s:.2f}-{max(b)*s:.2f}  on-off median {st.median(diff):+.2f}  [{" ".join(f"{x:+.2f}" for x in diff)}]')
