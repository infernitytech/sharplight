# #598: as bench/results/s505/summarize.py (best / median over the rounds of the process minima, ms, and the change of both to "off"),
# plus the processes kept and the median busy CPUs outside the pinned set ("busy").
# usage: summarize.py <file.jsonl> [max busyOut]   (processes with more busy CPUs outside their set are dropped)
import json, sys, collections, statistics as st
limit = float(sys.argv[2]) if len(sys.argv) > 2 else float('inf')
cells = collections.defaultdict(lambda: collections.defaultdict(list))
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get('busyOut', 0) <= limit:
        cells[r['model'], r['config']][r['variant']].append((r['minMs'], r['parity'], r.get('busyOut', 0)))
for key, vs in cells.items():
    off = [m for m, _, _ in vs['off']]
    if not off:
        continue
    print(*key, ' | '.join(f"{v} n{len(x)} {min(m for m, _, _ in x):.2f} / {st.median(m for m, _, _ in x):.2f} "
        f"({100 * (min(m for m, _, _ in x) / min(off) - 1):+.1f} / {100 * (st.median(m for m, _, _ in x) / st.median(off) - 1):+.1f} %) "
        f"busy {st.median(b for _, _, b in x):.1f}" + ('' if all(p for _, p, _ in x) else ' PARITY') for v, x in vs.items()))
