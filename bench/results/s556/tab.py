# min over rounds per cell: python3 tab.py sweep.txt [...]; prints cell -> state / prep / segpass / segfix / best prefill tok/s
import re, sys, collections
cells = collections.OrderedDict()
for f in sys.argv[1:]:
    for line in open(f):
        m = re.match(r"(.*?) r\d+ state=([\d.]*) prep=([\d.]*) qk=([\d.]*) segpass=([\d.]*) segfix=([\d.]*) \| best \d+ ms = ([\d.]+) tok/s", line)
        if not m: continue
        key = m.group(1); v = [float(x) if x else 0.0 for x in m.groups()[1:6]]; tps = float(m.group(7))
        c = cells.setdefault(key, [[1e9]*5, 0.0])
        c[0] = [min(a, b) for a, b in zip(c[0], v)]; c[1] = max(c[1], tps)
for k, (v, tps) in cells.items():
    st, prep, qk, sp, sf = v
    print(f"{k:40s} state {st:7.1f} prep {prep:6.1f} segpass {sp:5.1f} segfix {sf:6.1f} sum {st+sp+sf:7.1f} | {tps/1000:.1f}k")
