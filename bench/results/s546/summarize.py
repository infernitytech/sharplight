"""summarize.py [folder] [arm B] [min]: best median (with "min": best step minimum) of the rounds per point, arm B (argument 2, default 65: decode) against arm 0 (flash from 8 rows per run) in per cent."""
import collections, glob, re, sys
d = collections.defaultdict(list)
for f in sorted(glob.glob((sys.argv[1] if len(sys.argv) > 1 else ".") + "/round*.txt")):
    for l in open(f):
        m = re.match(r"(\S+) (\S+) arm (\w+) plain runs (\d+) rows (\d+) depth (\d+): median (\S+) min (\S+)", l)
        if m:
            n, p, a, r, rows, depth, med, low = m.groups()
            d[n, p, int(r), int(depth), int(rows), a].append(float(low if len(sys.argv) > 3 else med))
for key in sorted({k[:4] for k in d}):
    out = []
    for rows in sorted({k[4] for k in d if k[:4] == key}):
        a, b = d.get((*key, rows, "0")), d.get((*key, rows, sys.argv[2] if len(sys.argv) > 2 else "65"))
        if a and b:
            out.append(f"{rows}: {min(a):.2f}->{min(b):.2f} ({(min(b) / min(a) - 1) * 100:+.0f}%)")
    print(*key, "|", "  ".join(out))
