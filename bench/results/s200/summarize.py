#!/usr/bin/env python3
"""Tables of the s200 runs (#394): Qwen3-8B Q4_K_M prefill per length, new defaults (Q6_K int8 only for N >= 4096) vs the §199 rule."""
import glob, re, os, collections, statistics
os.chdir(os.path.dirname(os.path.abspath(__file__)))
def e2e(d, base, variants, title):
    r = collections.defaultdict(list)
    for f in glob.glob(f"{d}/e2e_*_r*.txt"):
        v = re.match(r"e2e_([a-z0-9]+)_r\d", os.path.basename(f))[1]
        for line in open(f):
            m = re.match(r"\[N=(\d+)\] prefill \d+ tok: best [\d.]+ ms = ([\d.]+) tok/s.*prefill median of 5: [\d.]+ ms = ([\d.]+)", line)
            if m:
                r[(int(m[1]), v)].append((float(m[2]), float(m[3])))
    if not r:
        return
    print(f"\n## {title}: tok/s, best per round / median of 5 per round; best of rounds and median of medians vs {base}")
    for n in sorted({k[0] for k in r}):
        b = max(x for x, _ in r[(n, base)])
        bm = statistics.median(m for _, m in r[(n, base)])
        print(f"N={n}: " + "  ".join(f"{v} best {'/'.join(f'{x:.0f}' for x, _ in r[(n, v)])} med {'/'.join(f'{m:.0f}' for _, m in r[(n, v)])} "
                                      f"(best {max(x for x, _ in r[(n, v)]) / b - 1:+.1%}, med {statistics.median(m for _, m in r[(n, v)]) / bm - 1:+.1%})"
                                      for v in variants if (n, v) in r))
for d in sorted(glob.glob("*/")):
    e2e(d.rstrip("/"), "old", ("old", "new"), d.rstrip("/"))
