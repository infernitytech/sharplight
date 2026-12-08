# #2382: per-kernel means (total / launches) of the q4z decode GEMMs and the step wall ms of BatchBench --profile outputs.
# usage: python3 -I sum.py prof/sl_*_decode16.txt ...
import re, sys
for p in sys.argv[1:]:
    t = open(p).read()
    wall = re.search(r'^\| \d+ \| [\d.]+ \| [^|]+\| ([^|]+)\|', t, re.M)
    gpu = re.search(r'profiled ([\d.]+) ms GPU per step', t)
    print(f"== {p.split('/')[-1]}: wall {wall.group(1).strip() if wall else '?'}; profiled GPU {gpu.group(1) if gpu else '?'} ms/step")
    for m in re.finditer(r'^\s+([\d.]+) ms\s+[\d.]+%\s+(\d+)x\s+min\s+([\d.]+) us\s+(matmul2? \[[^\]]+\](?:x2)? (q4z_g32c?|q8_0r|f16) .*?) T=', t, re.M):
        if 'q4z' not in m.group(5): continue
        tot, n, mn, name = float(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
        print(f"  {tot / n * 1e3:7.1f} us mean (min {mn}) {n:5d}x  {name}")
