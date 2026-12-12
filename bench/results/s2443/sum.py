# #2443: per-launch means / minima of the [6144 -> 5120] q4z matmuls (47 GDN out projections + 16 attention o projections per step) and
# the step figures of BatchBench --profile outputs; the unprofiled 16 / 64-row rows of ab/<variant>_r<i>.txt.
# usage: python3 -I sum.py ab/*_prof16_r*.txt ...   |   python3 -I sum.py --steps ab/before_r*.txt ab/after_r*.txt
import re, sys
args = sys.argv[1:]
if args and args[0] == '--steps':
    for p in args[1:]:
        t = open(p).read()
        rows = re.findall(r'^\| (\d+) \| [\d.]+ \| [^|]+\| ([^|]+)\|', t, re.M)
        print(f"{p.split('/')[-1]:>16}: " + "; ".join(f"{b} rows {w.strip()}" for b, w in rows))
    sys.exit()
for p in args:
    t = open(p).read()
    gpu = re.search(r'profiled ([\d.]+) ms GPU per step \(mean of \d+; min ([\d.]+)\); unprofiled before ([\d.]+) min / ([\d.]+) median', t)
    print(f"== {p.split('/')[-1]}: profiled GPU mean / min {gpu.group(1)} / {gpu.group(2)} ms, unprofiled {gpu.group(3)} min / {gpu.group(4)} median"
          if gpu else f"== {p}: ?")
    tot_all = 0.0
    for m in re.finditer(r'^\s+([\d.]+) ms\s+[\d.]+%\s+(\d+)x\s+min\s+([\d.]+) us\s+(matmul \[6144→5120\] (q4z_g32c?) (.*?)) T=', t, re.M):
        tot, n, mn, name = float(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
        tot_all += tot
        print(f"  {tot / n * 1e3:7.2f} us mean (min {mn:>5}) {n:5d}x  {tot:7.3f} ms  {name}")
    print(f"  all [6144→5120] q4z launches: {tot_all:.3f} ms")
