#!/usr/bin/env python3
"""#2465: rotated A/B of decode forms with watts beside tok/s. Runs bench/s2465/watt.sh once per arm and round, the arms' order rotated
by one each round (docs/notes/metal.md: never one run each), and prints per arm the rounds' values and their medians: tok/s (wall),
GPU ms per step, GPU watts, mean state, joule per token (watts x wall seconds per token).

usage: ab.py <model> <depth> <rounds> <arm>=<NAME=VALUE>[,<NAME=VALUE>...] ...     (an arm without switches: <arm>=; NAME starts with
  SHARPLIGHT_, a value may hold commas)
  e.g. ab.py ~/models/s2236/Qwen3-4B-4bit 0 3 groups=SHARPLIGHT_MTL_MV_G64_SUB=0 runs=SHARPLIGHT_MTL_MV_G64_SUB=1 sums=
env: as watt.sh (OUT, STEPS, RUNS, BATCH). Prints Markdown."""
import os
import re
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    model, depth, rounds = sys.argv[1], sys.argv[2], int(sys.argv[3])
    # An arm's switches part at the commas before a SHARPLIGHT_ name, so a value may hold commas (SHARPLIGHT_ATTN_DECODE_CFG=12,128,64; #2541).
    arms = [(a.split("=", 1)[0], [s for s in re.split(r",(?=SHARPLIGHT_)", a.split("=", 1)[1]) if s]) for a in sys.argv[4:]]
    results = {name: [] for name, _ in arms}
    for r in range(rounds):
        order = arms[r % len(arms):] + arms[:r % len(arms)]
        for name, switches in order:
            out = subprocess.run([os.path.join(HERE, "watt.sh"), model, f"ab_{name}_r{r}", depth, *switches],
                                 capture_output=True, text=True).stdout
            m = re.search(r"GPU ms median ([\d.]+).*wall ([\d.]+) ms/step = ([\d.]+) tok/s.* ([\d.]+) W, state P([\d.]+)", out)
            if not m:
                # A run too short for a power sample (a small model at depth 0) has no watts: its tok/s still count (#2541).
                m = re.search(r"GPU ms median ([\d.]+).*wall ([\d.]+) ms/step = ([\d.]+) tok/s()()", out)
                m = m and re.match("(.*);(.*);(.*);(.*);(.*)", ";".join([*m.groups()[:3], "nan", "nan"]))
            if not m:
                print(f"round {r} arm {name}: no result\n{out}", file=sys.stderr)
                continue
            gpu, wall, toks, watts, state = map(float, m.groups())
            results[name].append((toks, gpu, watts, state, watts * wall / 1000))
            print(f"round {r} {name}: {toks:.2f} tok/s, {gpu:.2f} ms, {watts:.1f} W, P{state:.1f}", file=sys.stderr)
    print("| form | tok/s (rounds) | tok/s | GPU ms per step | GPU W (rounds) | GPU W | state | J per token |")
    print("|---|---|---:|---:|---|---:|---:|---:|")
    for name, _ in arms:
        rows = results[name]
        if not rows:
            continue
        med = [statistics.median(col) for col in zip(*rows)]
        print(f"| {name} | {' / '.join(f'{x[0]:.2f}' for x in rows)} | {med[0]:.2f} | {med[1]:.2f} | "
              f"{' / '.join(f'{x[2]:.1f}' for x in rows)} | {med[2]:.1f} | P{med[3]:.1f} | {med[4]:.3f} |")


if __name__ == "__main__":
    main()
