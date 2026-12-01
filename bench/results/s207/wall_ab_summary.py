"""Summarizes wall_ab.sh output: median of the rounds' prefill medians (tok/s) and the per-round gain of the chunked form."""
import collections
import re
import statistics as st
import sys

runs = collections.defaultdict(dict)
for line in open(sys.argv[1]):
    m = re.match(r"(\S+) T=(\d+) round=(\d+) chunk=(\d) .*prefill median of \d+: \S+ ms = ([\d.]+) tok/s", line)
    if m:
        runs[(m[1], int(m[2]))][(int(m[3]), int(m[4]))] = float(m[5])
for (model, t), v in sorted(runs.items()):
    rounds = sorted({r for r, _ in v if (r, 0) in v and (r, 1) in v})
    gains = [(v[r, 1] / v[r, 0] - 1) * 100 for r in rounds]
    a, b = (st.median(v[r, c] for r in rounds) for c in (0, 1))
    print(f"{model} T={t} n={len(rounds)}: {a:.0f} -> {b:.0f} tok/s, {(b / a - 1) * 100:+.1f} % (per round {min(gains):+.1f} .. {max(gains):+.1f})")
