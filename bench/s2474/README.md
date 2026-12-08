# #2474: GPU power of Metal decode of GGUF Q4_K_M, and the Q4_K / Q6_K run steps (Mac mini M6)

Tools behind docs/benchmarks/2474.md; they build on `bench/s2465` (`watt.sh`, `ab.py`, `klass.swift`), `bench/s2445` and `bench/s2435`.

| file | what |
| --- | --- |
| `classes.sh` | the weight launch classes of Qwen3-4B Q4_K_M's decode step (Q4_K and Q6_K kernels) through `bench/s2465/klass.swift`, joined with the power log: watts, state and GB/s per class |
| `llama_watt.sh` | `llama-bench -p 0 -n 512 -r 3 -ngl 99 -fa 1` with the power log beside it: tok/s, and the mean watts of the samples with the GPU >= 99 % active |

```bash
S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s2474; M=~/models/s2236/q4km/Qwen3-4B-Q4_K_M.gguf
python3 bench/s2465/ab.py $M 0 3 groups=SHARPLIGHT_MTL_MV_KQ_SUB=0 runs=SHARPLIGHT_MTL_MV_KQ_SUB=1 sums=
bench/s2474/llama_watt.sh $M
# per launch class: dump the kernels of a form (with a per-launch profile beside), then run each alone
SHARPLIGHT_MTL_MV_KQ_SUB=0 SHARPLIGHT_MTL_DUMP_SOURCE=$S/msl SHARPLIGHT_MTL_PROFILE=1 SHARPLIGHT_PROFILE_TOP=400 SHARPLIGHT_BENCH_PREFILL_REPEATS=0 \
  SHARPLIGHT_BENCH_STEPS=64 python3 tools/gpu_lock.py -- sharplight $M --provider metal --bench 1 --ctx 256 --batch 2048
bench/s2474/classes.sh $S/msl groups
# quality through one-row decode steps
python3 tools/gpu_lock.py -- bench/PplBench/bin/Release/net11.0/PplBench $M --provider metal --text wiki.test.raw --seq 512 --chunk 1 --tokens 1024
```

What to know:

- The loop of `klass` runs at the state the governor picks for that kernel alone, which is not the state of the whole step: a class's
  ms per launch in the loop and in the model's per-launch profile (`SHARPLIGHT_MTL_PROFILE=1`, the GPU idles between launches) differ
  for the small classes (o, q / k / v, v). Read the watts and the state from the loop, the times from the profile and the A/B.
- `classes.sh` assumes the default layout, as `bench/s2465/classes.sh`.
