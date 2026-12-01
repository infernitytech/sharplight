# #505: per model, config and variant the best / median over the rounds of the process minima (ms) and the change of both to "off".
# usage: summarize.py <file.jsonl>
import json, sys, collections, statistics as st
cells = collections.defaultdict(lambda: collections.defaultdict(list))
for line in open(sys.argv[1]):
    r = json.loads(line)
    cells[r['model'], r['config']][r['variant']].append((r['minMs'], r['parity']))
for key, vs in cells.items():
    off = [m for m, _ in vs['off']]
    print(*key, ' | '.join(f"{v} {min(m for m, _ in x):.2f} / {st.median(m for m, _ in x):.2f} ({100 * (min(m for m, _ in x) / min(off) - 1):+.1f} / {100 * (st.median(m for m, _ in x) / st.median(off) - 1):+.1f} %)"
        + ('' if all(p for _, p in x) else ' PARITY') for v, x in vs.items()))
