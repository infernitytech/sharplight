"""#1653: where a 64-row decode step's period goes (SHARPLIGHT_STEP_PROFILE csv; docs/benchmarks/1653.md).

usage: python3 s1653_idle.py <steps.csv>...  Over decode-only steps with >= 60 rows: mean period (start to next start), GPU time,
emit flush while the GPU runs (overlap), device wait, process (sampling + commit), and the share of steps whose phase took > 0.5 ms.
"""
import csv
import sys

import numpy as np

for path in sys.argv[1:]:
    rows = list(csv.DictReader(open(path)))
    out = []
    for a, b in zip(rows, rows[1:]):
        if int(a["decode_rows"]) < 60 or int(a["prompt_rows"]):
            continue
        period = float(b["start_ms"]) - float(a["start_ms"])
        if period > 40:   # the next step started after an idle engine (end of a round)
            continue
        f = lambda k: float(a[k] or 0)
        out.append((period, f("gpu_ms"), f("overlap_ms"), f("wait_ms"), f("process_ms")))
    m = np.array(out)
    mean = m.mean(0)
    print(f"{path}: steps {len(m)}  period {mean[0]:.2f}  gpu {mean[1]:.2f}  idle {mean[0] - mean[1]:.2f}  overlap {mean[2]:.2f}"
          f" (>0.5 ms {np.mean(m[:, 2] > 0.5):.0%})  wait {mean[3]:.2f}  wait+overlap-gpu {mean[3] + mean[2] - mean[1]:.2f}"
          f"  process {mean[4]:.3f} (>0.5 ms {np.mean(m[:, 4] > 0.5):.0%})")
