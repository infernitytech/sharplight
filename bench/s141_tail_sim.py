#!/usr/bin/env python3
"""Tail split of attn_prefill_native.cu (FN_TAIL, docs/benchmarks.md section 141): block-scheduler model.

The blocks of a launch start in grid order (longest query tiles first), each on the SM slot that frees first. This script replays that
greedily (exact) and with the kernel's fluid estimate, for the kernel's eight candidate plans, and prints the makespan of the plain grid
against the plan the kernel would pick (relative to the ideal total / slots). Costs are in key tiles (--keys) per block, plus C0 per
block and EX per split piece (the merge), as in the kernel. "gate" is the mean gain after 2,048 / 6,144 / 14,336 keys that decides whether the
lowering takes the split (TailSplitModel.Gain: at least 5 % at head sizes up to 128 / 64 keys per tile, 4 % above / 32; section 242).

usage: s141_tail_sim.py [--slots 82,188] [--heads 32] [--rows 2048] [--past 0,2048,6144,14336] [--keys 64]
"""
import argparse
import heapq
import math

C0, EX = 1.0, 1.0
CANDIDATES = [(1, 1), (2, 4), (2, 8), (3, 4), (3, 8), (4, 4), (4, 8), (4, 16)]   # (KMAX, MINP), FN_TAIL_NC


def tiles(rows, past, br=128, bc=64):
    nt = (rows + br - 1) // br
    return [math.ceil((past + min(rows, (b + 1) * br)) / bc) for b in range(nt - 1, -1, -1)]   # grid order


def plan(kts, heads, slots, kmax, minp, cap):
    total = sum(kts) * heads
    done, ks = 0, []
    for kt in kts:
        rem = (total - done) / slots
        k = 1
        if kmax > 1 and kt > rem:
            k = min(kmax, math.ceil(kt / max(rem, 1.0)), max(1, kt // minp))
        ks.append(k)
        done += kt * heads
    return ks if sum(k - 1 for k in ks) <= cap else None


def costs(kts, heads, ks):
    out = []
    for kt, k in zip(kts, ks):
        out += [kt / k + C0 + (EX if k > 1 else 0.0)] * (heads * k)
    return out


def exact(c, slots):
    h = [0.0] * slots
    for x in c:
        heapq.heappush(h, heapq.heappop(h) + x)
    return max(h)


def fluid(kts, heads, ks, slots):
    work, j, span = 0.0, 0, 0.0
    for kt, k in zip(kts, ks):
        w, m = kt / k + C0 + (EX if k > 1 else 0.0), heads * k
        last = work + (m - 1) * w
        start = 0.0 if j + m - 1 < slots else max(0.0, (last - slots * w * 0.5) / slots)
        span = max(span, start + w)
        work += m * w
        j += m
    return span


def replay(kts, heads, slots):
    """Plain makespan, the makespan of the plan the fluid estimate picks, and that plan."""
    cap = (len(kts) + 1) // 2
    plain = [1] * len(kts)
    plans = [p for p in (plan(kts, heads, slots, k, m, cap) for k, m in CANDIDATES) if p is not None]
    pick = min(plans, key=lambda p: fluid(kts, heads, p, slots))
    return exact(costs(kts, heads, plain), slots), exact(costs(kts, heads, pick), slots), pick


def gate(slots, heads, rows, bc):
    gains = []
    for past in (2048, 6144, 14336):
        a, b, _ = replay(tiles((rows + 127) // 128 * 128, past, bc=bc), heads, slots)
        gains.append(1 - b / a)
    return sum(gains) / len(gains)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", default="82,188")
    ap.add_argument("--heads", default="32")
    ap.add_argument("--rows", default="2048")
    ap.add_argument("--past", default="0,2048,6144,14336")
    ap.add_argument("--keys", type=int, default=64)
    a = ap.parse_args()
    for slots in map(int, a.slots.split(",")):
        for heads in map(int, a.heads.split(",")):
            for rows in map(int, a.rows.split(",")):
                g = gate(slots, heads, rows, a.keys)
                print(f"slots {slots} heads {heads} rows {rows}: gate {100 * g:.1f} % -> {'split' if g >= (0.05 if a.keys >= 64 else 0.04) else 'plain'}")
                for past in map(int, a.past.split(",")):
                    kts = tiles(rows, past, bc=a.keys)
                    ideal = sum(costs(kts, heads, [1] * len(kts))) / slots
                    plain, tail, pick = replay(kts, heads, slots)
                    print(f"slots {slots} heads {heads} rows {rows} past {past}: plain {plain / ideal:.3f} -> tail {tail / ideal:.3f} (pieces {pick})")


if __name__ == "__main__":
    main()
