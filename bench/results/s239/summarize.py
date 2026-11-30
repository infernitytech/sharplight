"""Minimum GPU ms per cell over the repetitions of ab.sh: old / derived (delta)."""
import sys, collections
cells = collections.defaultdict(list)
for line in open(sys.argv[1]):
    p = line.split()
    if len(p) == 8 and p[5] != "None":
        cells[(p[1], p[2], p[3], p[4][3:])].append(float(p[5]))
for m, b, mode in sorted({k[:3] for k in cells}):
    old, new = cells[(m, b, mode, "old")], cells[(m, b, mode, "derived")]
    if old and new:
        print(f"{m:26} {b} {mode:9} old {min(old):7.3f} derived {min(new):7.3f} {100 * (min(new) / min(old) - 1):+6.1f} %   {old} {new}")
