# Minimum per point over several sweep.sh outputs (#593), in sweep.sh's line format, for bench/results/s500/{sweep,pick}.py.
# usage: merge.py sweep.txt sweep_r2.txt ... > min.txt
import re, sys
best = {}
for f in sys.argv[1:]:
    for l in open(f):
        m = re.match(r'(\d+:\w_c\d_t\d_k\d)\s+([\d.]+) ms', l)
        if m and (m[1] not in best or float(m[2]) < best[m[1]]):
            best[m[1]] = float(m[2])
for k, v in best.items():
    print(f'{k:24s} {v:.3f} ms')
