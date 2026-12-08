#!/usr/bin/env python3
"""#2445: joins the phases of bench/s2445/gov.swift with a `gpu_power <ms> --states` log of the same run: per phase the GPU's watts,
active share and state residencies over the phase's last three quarters (the first quarter is the governor's transition).

usage: gov_join.py <gov output> <power log>"""
import sys

sys.path.insert(0, __import__("os").path.dirname(__file__))
from steps import mean_state, power, states_text  # noqa: E402


def main():
    pw = power(sys.argv[2])
    print(f"{'phase':18s} {'ms/dispatch':>11s} {'GB/s':>5s} {'GPU idle ms':>11s} {'W':>5s} {'active':>6s} {'state':>6s}  residency")
    for line in open(sys.argv[1]):
        f = line.split()
        if not f or f[0] != "phase":
            continue
        t0, t1 = float(f[2]), float(f[3])
        inside = [p for p in pw if t0 + (t1 - t0) / 4 < p[0] <= t1 and p[1] < 60]
        total = {}
        for p in inside:
            for k, v in p[3].items():
                total[k] = total.get(k, 0) + v
        n = max(1, len(inside))
        states = {k: round(v / n) for k, v in total.items()}
        rate = f[f.index("GB/s") - 1] if "GB/s" in f else ""
        print(f"{f[1]:18s} {f[f.index('median') + 1]:>11s} {rate:>5s} {f[f.index('idle') + 1]:>11s} {sum(p[1] for p in inside) / n:5.1f} "
              f"{sum(p[2] for p in inside) / n:5.0f}% {'P%.1f' % mean_state(states):>6s}  {states_text(states)}")


if __name__ == "__main__":
    main()
