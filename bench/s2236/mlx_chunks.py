#!/usr/bin/env python3
"""Gap analysis helper of #2236: mlx-lm's prefill time per 2,048-token chunk by depth, to split a long prefill into the part that
does not depend on the depth (GEMMs, norms: the chunk at depth 0) and the part that grows with it (attention over the cache).

usage: mlx_chunks.py <model dir> [--tokens 16384] [--chunk 2048] [--reps 3]
Prints the best time of each chunk over --reps prefills (ms) and a least-squares line ms = a + b * depth/1000."""
import argparse
import random
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    model, _ = load(a.model)
    rng = random.Random(1)
    tokens = mx.array([rng.randrange(1000, 50000) for _ in range(a.tokens)])
    best = {}
    for rep in range(a.reps + 1):
        cache = make_prompt_cache(model)
        for start in range(0, a.tokens, a.chunk):
            t = time.perf_counter()
            model(tokens[start:start + a.chunk][None], cache=cache)
            mx.eval([c.state for c in cache])  # as generate_step's prefill: the cache only, no logits
            ms = (time.perf_counter() - t) * 1000
            if rep > 0:
                best[start] = min(best.get(start, ms), ms)
            mx.clear_cache()
    xs = [d / 1000 for d in best]
    ys = list(best.values())
    n = len(xs)
    mxs, mys = sum(xs) / n, sum(ys) / n
    b = sum((x - mxs) * (y - mys) for x, y in zip(xs, ys)) / sum((x - mxs) ** 2 for x in xs)
    print("depth ms: " + " ".join(f"{d}:{v:.1f}" for d, v in best.items()))
    print(f"total {sum(ys):.0f} ms = {a.tokens / sum(ys) * 1000:.0f} tok/s; fit ms = {mys - b * mxs:.1f} + {b:.2f} * depth/1000; "
          f"depth-0 chunk x {n} = {ys[0] * n:.0f} ms, rest {sum(ys) - ys[0] * n:.0f} ms")


if __name__ == "__main__":
    main()
