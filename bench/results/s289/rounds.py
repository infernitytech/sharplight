#!/usr/bin/env python3
"""Per-round step statistics of a step profile (rounds split at gaps of more than 250 ms between steps).
usage: rounds.py <steps.csv>..."""
import csv, statistics, sys
def num(r, k):
    try: return float(r.get(k) or 0)
    except ValueError: return 0.0
for f in sys.argv[1:]:
    rows = list(csv.DictReader(open(f)))
    rounds, cur, last = [], [], None
    for r in rows:
        t = num(r, "start_ms")
        if last is not None and t - last > 250: rounds.append(cur); cur = []
        cur.append(r); last = t
    rounds.append(cur)
    for i, rr in enumerate(rounds):
        prompt = [r for r in rr if num(r, "prompt_rows") > 0]
        if not prompt: continue
        need = []
        for r in prompt:
            n = int(num(r, "decode_rows") + num(r, "prompt_rows")); need.append((-n) % 64)
        padded = [r for r in prompt if num(r, "pad_rows") > 0]
        unpadded_needing = [n for r, n in zip(prompt, need) if num(r, "pad_rows") == 0 and n > 0]
        rec = [r for r in prompt if r["recorded"] == "1"]
        recms = [num(r, "record_ms") for r in rec if num(r, "record_ms") > 0]
        price = [(r.get("shape_row_ms"), r.get("shape_record_ms")) for r in rr if r.get("shape_row_ms")]
        chunk = statistics.median([num(r, "prompt_rows") for r in prompt])
        print(f"{f.split('/')[-1]:<32} part {i}: steps {len(rr):4d} prompt {len(prompt):3d} (median prompt rows {chunk:.0f}) padded {len(padded):3d} "
              f"unpadded-but-unaligned {len(unpadded_needing):3d} (pad needed {statistics.mean(unpadded_needing) if unpadded_needing else 0:.0f}) "
              f"recorded prompt steps {len(rec):2d} ({statistics.mean(recms) if recms else 0:.1f} ms)"
              + (f" price row/rec {price[-1][0]}/{price[-1][1]}" if price else ""))
