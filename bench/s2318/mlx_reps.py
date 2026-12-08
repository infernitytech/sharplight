"""Consecutive 16,384-token prefills of mlx-lm (8 passes of 2,048 rows from an empty cache), total and first / last pass per repetition:
shows the drift of back-to-back runs (#2318, docs/benchmarks/2318.md).

usage: ~/.venvs/vllm-metal/bin/python bench/s2318/mlx_reps.py <mlx model folder> [repetitions = 9]
"""
import random, sys, time
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
model, _ = load(sys.argv[1])
rng = random.Random(1)
tokens = mx.array([rng.randrange(1000, 50000) for _ in range(16384)])
for rep in range(int(sys.argv[2]) if len(sys.argv) > 2 else 9):
    cache = make_prompt_cache(model); t0 = time.perf_counter(); parts = []
    for start in range(0, 16384, 2048):
        t = time.perf_counter()
        model(tokens[start:start + 2048][None], cache=cache); mx.eval([c.state for c in cache])
        parts.append((time.perf_counter() - t) * 1e3); mx.clear_cache()
    print(f"rep {rep}: {(time.perf_counter() - t0)*1e3:.0f} ms  first {parts[0]:.0f} last {parts[-1]:.0f}", flush=True)
