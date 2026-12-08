#!/usr/bin/env python3
"""#2435: summary of a gpu_power --states log: mean GPU watts and mean performance state over the busy samples (GPU active >= 90 %),
the seconds at the top state before the first sample that leaves it, and with --timeline one line per --every (10) samples.

usage: power_summary.py <log> [--timeline] [--every N]"""
import re
import sys


def parse(path):
    rows = []
    for line in open(path):
        m = re.match(r"([\d.]+) gpu ([\d.]+) active (\d+)%(.*?) \|", line)
        if not m:
            continue
        states = {int(k): int(v) for k, v in re.findall(r"P(\d+)=(\d+)%", m.group(4))}
        rows.append((float(m.group(1)), float(m.group(2)), int(m.group(3)), states))
    return rows


def mean_state(states):
    total = sum(states.values())
    return sum(k * v for k, v in states.items()) / total if total else 0


def main():
    rows = parse(sys.argv[1])
    busy = [r for r in rows if r[2] >= 90]
    if not busy:
        print("no busy samples")
        return
    top = max(max(r[3], key=r[3].get) for r in busy)
    at_top = 0
    for r in busy:
        if r[3].get(top, 0) < 90:
            break
        at_top += 1
    span = (busy[-1][0] - busy[0][0]) / 1000
    print(f"GPU {sum(r[1] for r in busy) / len(busy):.1f} W, state P{sum(mean_state(r[3]) for r in busy) / len(busy):.1f} over {span:.0f} s busy, "
          f"P{top} for the first {at_top * span / max(1, len(busy) - 1):.0f} s, last 5 s {sum(r[1] for r in busy[-10:]) / len(busy[-10:]):.1f} W "
          f"P{sum(mean_state(r[3]) for r in busy[-10:]) / len(busy[-10:]):.1f}")
    if "--timeline" in sys.argv:
        every = int(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 10
        t0 = rows[0][0]
        for i in range(0, len(rows), every):
            part = rows[i:i + every]
            print(f"  {(part[0][0] - t0) / 1000:6.1f} s  {sum(r[1] for r in part) / len(part):5.1f} W  P{sum(mean_state(r[3]) for r in part) / len(part):.1f}")


if __name__ == "__main__":
    main()
