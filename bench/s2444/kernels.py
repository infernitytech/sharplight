#!/usr/bin/env python3
"""#2444: per-launch-class GPU time of SHARPLIGHT_MTL_PROFILE=1 profiles (bench/s2236/sharplight_profile.sh), side by side.

usage: kernels.py [--phase prefill|decode] [--min-ms 0.5] <profile.txt>...
A class is a launch label without its node name (layers.7.ffn_out -> ffn_out, mul_526 -> mul); the cell is the class's summed GPU ms
(the sum of each launch's minimum would hide nothing here: prefill launches run once). Several profiles of one variant: pass them all,
columns are in argument order; a label of the form <name>=<file> names a column."""
import re
import sys


def classes(path, phase):
    section, out, total = None, {}, 0.0
    for line in open(path, errors="replace"):
        m = re.match(r"--- (prefill|decode)", line)
        if m:
            section = m.group(1)
            continue
        if section != phase:
            continue
        m = re.match(r"GPU time ([\d.]+) ms", line)
        if m:
            total = float(m.group(1))
            continue
        m = re.match(r"\s+([\d.]+) ms\s+[\d.]+%\s+(\d+)x\s+min\s+[\d.]+ us\s+(.*)", line)
        if not m:
            continue
        name = re.sub(r"\s+T=\d+,R=\d+.*$", "", m.group(3))
        name = re.sub(r"\b(?:[\w]+\.)*layers?\.\d+\.", "", name)
        name = re.sub(r"\b(\w+?)_\d+\b", r"\1", name)
        name = re.sub(r"\b\d+\b(?=\s|$)", "", name) if name.startswith("attention") else name
        c = out.setdefault(name, [0.0, 0])
        c[0] += float(m.group(1))
        c[1] += int(m.group(2))
    return total, out


def main():
    args, phase, floor = sys.argv[1:], "prefill", 0.5
    while args and args[0].startswith("--"):
        if args[0] == "--phase":
            phase = args[1]
        elif args[0] == "--min-ms":
            floor = float(args[1])
        args = args[2:]
    cols = [(a.split("=", 1) if "=" in a else (a.rsplit("/", 1)[-1].removeprefix("prof_").removesuffix(".txt"), a)) for a in args]
    data = [classes(path, phase) for _, path in cols]
    names = sorted({n for _, c in data for n in c}, key=lambda n: -max(c.get(n, [0])[0] for _, c in data))
    width = max(12, *(len(label) for label, _ in cols))
    print(f"{'launches':>8} " + " ".join(f"{label:>{width}}" for label, _ in cols) + "  class")
    print(f"{'':>8} " + " ".join(f"{total:>{width}.1f}" for total, _ in data) + "  GPU ms of the pass")
    for n in names:
        if max(c.get(n, [0])[0] for _, c in data) < floor:
            continue
        count = max(c.get(n, [0, 0])[1] for _, c in data)
        print(f"{count:>8} " + " ".join(f"{c[n][0]:>{width}.2f}" if n in c else f"{'-':>{width}}" for _, c in data) + f"  {n}")


if __name__ == "__main__":
    main()
