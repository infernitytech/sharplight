#!/usr/bin/env python3
"""Per-step logit distances of teacher-forced greedy traces (#125).

Runs that decode the same token history can be compared step by step:
  sharplight <model.gguf> --cpu -p <prompt> -n <N> --trace a.json   with SHARPLIGHT_TRACE_IDS=<ids> SHARPLIGHT_TRACE_LOGITS=a.bin
  (the same with --disable-features int_dot -> b.bin, etc.), and llamacpp_greedy.c with its logits flag (a JSON "logits" list).
The first file is the reference; for every step the script prints the RMS distance of each other run to it and every run's gap
between the reference's top two tokens (a negative gap means that run flips the reference's choice).

  step_logits.py ref.bin other.bin [llama.json ...]
"""
import json
import sys

import numpy as np


def load(path, steps=None):
    if path.endswith(".json"):
        return np.array(json.load(open(path))["logits"], np.float32)
    data = np.fromfile(path, np.float32)
    return data.reshape(steps, -1) if steps else data


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    others = sys.argv[2:]
    steps = next((load(p).shape[0] for p in others if p.endswith(".json")), None)
    if steps is None:
        sys.exit("pass at least one llama.cpp JSON (it fixes the number of steps of the raw files)")
    ref = load(sys.argv[1], steps)
    runs = [load(p, steps) for p in others]
    n = min([ref.shape[0]] + [r.shape[0] for r in runs])
    total = np.zeros(len(runs))
    for s in range(n):
        top = np.argsort(-ref[s])[:2]
        rms = [float(np.sqrt(((r[s] - ref[s]) ** 2).mean())) for r in runs]
        total += rms
        gaps = " ".join(f"{r[s][top[0]] - r[s][top[1]]:+.3f}" for r in runs)
        print(f"step {s:3d}  rms {' '.join(f'{x:.3f}' for x in rms)}  top-2 gap ref {ref[s][top[0]] - ref[s][top[1]]:+.3f} runs {gaps}")
    print("mean rms " + " ".join(f"{others[i]}={total[i] / n:.3f}" for i in range(len(runs))))


if __name__ == "__main__":
    main()
