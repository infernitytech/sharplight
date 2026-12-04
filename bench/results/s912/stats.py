import re, sys, statistics as st
for path in sys.argv[1:]:
    rows = {}
    for line in open(path):
        m = re.match(r"(\S+)_(\d) \| prompt: \d+ tok in (\d+) ms \| majflt=(\d*)", line)
        if not m: continue
        rows.setdefault(m.group(2), []).append((int(m.group(3)), int(m.group(4) or 0)))
    for v, r in sorted(rows.items()):
        t = sorted(x[0] / 1000 for x in r); f = sorted(x[1] for x in r if x[1])
        print(f"{path} requeue={v}: n={len(r)} prompt median {st.median(t):.2f} s, min {t[0]:.2f}, max {t[-1]:.2f}; runs > 11 s: {sum(x > 11 for x in t)}; "
              f"faults median {st.median(f):.0f}, max {f[-1]}; runs > 8,000 faults: {sum(x > 8000 for x in f)}")
