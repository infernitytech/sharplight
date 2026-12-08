"""#2435: mlx-lm's time per 2,048-row pass of consecutive 16,384-token prefills (as bench/s2318/mlx_reps.py, every pass printed), the
counterpart of cb_passes.py's table. mlx evaluates a pass lazily in one go; the time is the wall time of the pass.

usage: ~/.venvs/vllm-metal/bin/python bench/s2435/mlx_passes.py <mlx model folder> [repetitions = 4] [tokens = 16384]"""
import random
import sys
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

model, _ = load(sys.argv[1])
total = int(sys.argv[3]) if len(sys.argv) > 3 else 16384
rng = random.Random(1)
tokens = mx.array([rng.randrange(1000, 50000) for _ in range(total)])
for rep in range(int(sys.argv[2]) if len(sys.argv) > 2 else 4):
    cache = make_prompt_cache(model)
    t0 = time.perf_counter()
    parts = []
    for start in range(0, total, 2048):
        t = time.perf_counter()
        model(tokens[start:start + 2048][None], cache=cache)
        mx.eval([c.state for c in cache])
        parts.append((time.perf_counter() - t) * 1e3)
        mx.clear_cache()
    print(f"rep {rep}: {(time.perf_counter() - t0) * 1e3:.0f} ms | " + " ".join(f"{p:.0f}" for p in parts), flush=True)
