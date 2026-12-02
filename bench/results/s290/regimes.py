#!/usr/bin/env python3
"""#674: chunk regime of each loadgen round in step profiles. Rounds are split at gaps of more than 250 ms between steps
(the requests of a round keep the steps going; the text check after the rounds runs single prompts and is skipped). Per round: decoding prompt
steps (some decode rows) by size, small (at most 320 rows: the 256-row chunks of 16 slots) or large, and their median rows / GPU time;
a round with at most 4 large ones ran small chunks. Host stalls: steps of the round whose decoder time exceeds their GPU\ntime by more than 5 ms (a loaded host).
usage: regimes.py <steps.csv>..."""
import csv, statistics, sys
def num(r, k):
    try: return float(r.get(k) or 0)
    except ValueError: return 0.0
for f in sys.argv[1:]:
    rows = list(csv.DictReader(open(f)))
    parts, cur, last = [], [], None
    for r in rows:
        t = num(r, "start_ms")
        if last is not None and t - last > 250: parts.append(cur); cur = []
        cur.append(r); last = t
    parts.append(cur)
    out = []
    for i, pr in enumerate(parts):
        steps = [r for r in pr if num(r, "prompt_rows") > 0 and num(r, "decode_rows") > 0]
        if len(steps) < 10: continue
        rows_ = [num(r, "decode_rows") + num(r, "prompt_rows") + num(r, "pad_rows") for r in steps]
        small = sum(1 for n in rows_ if n <= 320); large = len(rows_) - small
        ms = [num(r, "gpu_ms") for r in steps]
        wall = lambda r: num(r, "pack_ms") + num(r, "upload_ms") + num(r, "run_ms") + num(r, "read_ms")
        stalls = sum(1 for r in pr if wall(r) > num(r, "gpu_ms") + 5)
        out.append(f"part {i}: decoding prompt steps {len(steps):3d} small {small:3d} large {large:3d} "
                   f"(median rows {statistics.median(rows_):.0f}, gpu ms {statistics.median(ms):.1f}, max {max(ms):.1f}) -> "
                   f"host stalls {stalls:3d} -> {'small chunks' if large <= 4 else 'large chunks' if large >= small else 'mixed'}")
    print(f.split('/')[-1]); [print("   ", o) for o in out]
