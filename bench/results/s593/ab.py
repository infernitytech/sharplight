# Summary of ab.sh's output (#593): prefill median-of-5 ranges per length and form, ratio of means, decode medians.
import re, statistics as st, sys
d = {}
for l in open(sys.argv[1]):
    m = re.match(r'p\d tma=(\d) N=(\d+) ', l)
    pf = re.search(r'prefill median of 5: [\d.]+ ms = ([\d.]+) tok/s', l); dc = re.search(r'decode: best [\d.]+, median ([\d.]+)', l)
    if m and pf: d.setdefault((int(m[2]), int(m[1])), []).append((float(pf[1]), float(dc[1])))
for n in sorted({k[0] for k in d}):
    off, on = d[(n, 0)], d[(n, 1)]
    r = lambda v: '%.0f-%.0f' % (min(v), max(v))
    print(f'{n:5d} off {r([x[0] for x in off])} on {r([x[0] for x in on])} {100 * (st.mean(x[0] for x in on) / st.mean(x[0] for x in off) - 1):+.1f} %'
          f'  decode off {min(x[1] for x in off):.2f}-{max(x[1] for x in off):.2f} on {min(x[1] for x in on):.2f}-{max(x[1] for x in on):.2f}')
