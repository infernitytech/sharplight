#!/usr/bin/env python3
"""#2445: mlx-lm's decode at depth beside a `gpu_power <ms> --states` log. The generation of bench/s2236/mlx_bench.py (generate_step,
greedy, f16 KV, mx.async_eval pipelining as mlx-lm ships it: the next step is submitted before the previous token is read): per
depth one untimed run, then --reps runs of a prefill and 64 decoded tokens. Prints per run the decode window on the uptime clock
(ms, gpu_power's clock) and the token times, then with a power log the GPU's watts and state residencies inside each window.

usage: mlx_decode.py <model dir> [--tg 16384] [--reps 3] [--batch 2048] [--power pw.txt]
       mlx_decode.py --join <own output> <power log>       (the table again from a saved output)"""
import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

NEW = 64


def uptime_ms():
    return time.clock_gettime_ns(time.CLOCK_UPTIME_RAW) / 1e6


def join(lines, power_log):
    from steps import mean_state, power, states_text
    pw = power(power_log)
    for line in lines:
        f = line.split()
        if not f or f[0] != "decode":
            continue
        t0, t1 = float(f[4]), float(f[5])
        inside = [p for i, p in enumerate(pw) if i > 0 and pw[i - 1][0] >= t0 and p[0] <= t1 and p[1] < 60]
        total = {}
        for p in inside:
            for k, v in p[3].items():
                total[k] = total.get(k, 0) + v
        n = max(1, len(inside))
        states = {k: round(v / n) for k, v in total.items()}
        print(f"depth {f[1]} run {f[3]}: {f[7]} tok/s, {sum(p[1] for p in inside) / n:.1f} W, active {sum(p[2] for p in inside) / n:.0f} %, "
              f"state P{mean_state(states):.1f} ({states_text(states)})")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--join":
        join(open(sys.argv[2]).read().splitlines(), sys.argv[3])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tg", default="16384")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--power")
    a = ap.parse_args()
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import generate_step
    model, _ = load(a.model)
    rng = random.Random(1)
    lines = []
    for depth in [int(c) for c in a.tg.split(",") if c]:
        tokens = [rng.randrange(1000, 50000) for _ in range(max(depth, 1))]
        for run in range(-1, a.reps):   # run -1: untimed
            mx.clear_cache()
            gen = generate_step(mx.array(tokens), model, max_tokens=NEW + 1, prefill_step_size=a.batch)
            next(gen)
            stamps = [uptime_ms()]
            for _ in range(NEW):
                next(gen)
                stamps.append(uptime_ms())
            gen.close()
            if run < 0:
                continue
            steps = sorted(b - c for b, c in zip(stamps[1:], stamps))
            line = (f"decode {depth} run {run} {stamps[0]:.1f} {stamps[-1]:.1f} tok/s {NEW / (stamps[-1] - stamps[0]) * 1000:.2f} "
                    f"ms/token median {steps[NEW // 2]:.2f} min {steps[0]:.2f} max {steps[-1]:.2f}")
            lines.append(line)
            print(line, flush=True)
    if a.power:
        time.sleep(0.3)
        join(lines, a.power)


if __name__ == "__main__":
    main()
