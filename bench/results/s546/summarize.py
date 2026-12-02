"""summarize.py [folder]: best median of the rounds per point, decode (arm 65) against flash (arm 0) in per cent."""
import collections, glob, re, sys
d = collections.defaultdict(list)
for f in sorted(glob.glob((sys.argv[1] if len(sys.argv) > 1 else ".") + "/round*.txt")):
    for l in open(f):
        m = re.match(r"(\S+) (\S+) arm (\d+) plain runs (\d+) rows (\d+) depth (\d+): median (\S+) min (\S+)", l)
        if m:
            n, p, a, r, rows, depth, med, _ = m.groups()
            d[n, p, int(r), int(depth), int(rows), int(a)].append(float(med))
for key in sorted({k[:4] for k in d}):
    out = []
    for rows in sorted({k[4] for k in d if k[:4] == key}):
        a, b = d.get((*key, rows, 0)), d.get((*key, rows, 65))
        if a and b:
            out.append(f"{rows}: {min(a):.2f}->{min(b):.2f} ({(min(b) / min(a) - 1) * 100:+.0f}%)")
    print(*key, "|", "  ".join(out))
