#!/usr/bin/env python3
"""#1862: per-run table of the BatchBench outputs of ab.sh (x.<label>.<rep>.txt): attention / gate launch minima and means per layer,
the FFN gate-up GEMM's minimum as clock reference, the step's GPU minimum; then medians per form (label prefix up to the _g digit)."""
import glob, re, statistics, sys, os
d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")
rows = []
for f in sorted(glob.glob(os.path.join(d, "x.*.txt")), key=os.path.getmtime):
    t = open(f).read()
    lab = os.path.basename(f)[2:-4]
    m = re.search(r"^\| 0 \| 2048 \(1\) \| [\d.]+ \| [^|]+\| ([\d.]+) / ([\d.]+), ([\d.]+);", t, re.M)
    if not m:
        continue
    def k(pat):
        for line in t.splitlines():
            if re.search(pat, line) and "batch[" not in line:
                p = line.split()
                tot, n, mn = float(p[0]), int(p[3][:-1]), float(p[5])
                return mn, tot * 1000 / n
        return None, None
    am, aa = k(r" attention ")
    gm, ga = k(r"fused\[Sigmoid,Mul\] main")
    cm, _ = k(r"matmul2 \[5120")
    rows.append((lab, float(m.group(3)), am, aa, gm, ga, cm))
print("| run | step GPU min (ms) | attention min / mean (µs) | gate launch min / mean (µs) | sum of minima | gate-up GEMM min (µs) |")
print("|---|---:|---:|---:|---:|---:|")
for lab, s, am, aa, gm, ga, cm in rows:
    g = f"{gm:.1f} / {ga:.1f}" if gm else "—"
    print(f"| {lab} | {s:.2f} | {am:.1f} / {aa:.1f} | {g} | {am + (gm or 0):.1f} | {cm:.1f} |")
forms = {}
for r in rows:
    forms.setdefault(re.sub(r"_g(\d).*", r"_g\1", r[0]), []).append(r)
print()
print("| form | runs | step GPU min median (ms) | attention min median | gate min median | attention + gate (median of per-run sums) | per-layer mean (attention + gate) median |")
print("|---|---:|---:|---:|---:|---:|---:|")
for f, rs in forms.items():
    med = lambda xs: statistics.median(xs)
    gm = [r[4] for r in rs if r[4]]
    print(f"| {f} | {len(rs)} | {med([r[1] for r in rs]):.2f} | {med([r[2] for r in rs]):.1f} | {med(gm) if gm else 0:.1f} | "
          f"{med([r[2] + (r[4] or 0) for r in rs]):.1f} | {med([r[3] + (r[5] or 0) for r in rs]):.1f} |")
