# #2476: the Q5_K run step of the Metal split-K matvecs, measured on Qwen3-4B Q5_K_M (Mac mini M6)

Tools behind docs/benchmarks/2476.md; they build on `bench/s2465` (`watt.sh`, `ab.py`, `klass.swift` with its `q5k:` fill), `bench/s2474`
(`llama_watt.sh`), `bench/s2445` and `bench/s2435`.

| file | what |
| --- | --- |
| `classes.sh` | the weight launch classes of Qwen3-4B Q5_K_M's decode step (Q5_K and Q6_K kernels) through `bench/s2465/klass.swift`, joined with the power log: watts, state and GB/s per class |

```bash
S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s2476; M=~/models/s2236/q5km/Qwen3-4B-Q5_K_M.gguf     # unsloth/Qwen3-4B-GGUF
# MV_Q5K_SUB sets Q5_K's step alone (SHARPLIGHT_MTL_MV_KQ_SUB would switch the file's Q6_K tensors too)
OUT=$S python3 bench/s2465/ab.py $M 0 3 groups=SHARPLIGHT_MTL_MV_MACROS=MV_Q5K_SUB=0 runs=SHARPLIGHT_MTL_MV_MACROS=MV_Q5K_SUB=1 \
  sums=SHARPLIGHT_MTL_MV_MACROS=MV_Q5K_SUB=2 unpack=
OUT=$S bench/s2474/llama_watt.sh $M
# per launch class: dump the kernels of a form (with a per-launch profile beside), then run each alone
SHARPLIGHT_MTL_MV_MACROS=MV_Q5K_SUB=0 SHARPLIGHT_MTL_DUMP_SOURCE=$S/msl SHARPLIGHT_MTL_PROFILE=1 SHARPLIGHT_PROFILE_TOP=400 SHARPLIGHT_BENCH_PREFILL_REPEATS=0 \
  SHARPLIGHT_BENCH_STEPS=64 python3 tools/gpu_lock.py -- sharplight $M --provider metal --bench 1 --ctx 256 --batch 2048
bench/s2476/classes.sh $S/msl groups
# quality through one-row decode steps
python3 tools/gpu_lock.py -- bench/PplBench/bin/Release/net11.0/PplBench $M --provider metal --text wiki.test.raw --seq 512 --chunk 1 --tokens 1024
```

What to know: as `bench/s2474/README.md` (read watts and state from the `klass` loop, times from the profile and the A/B; the small
classes' state in the loop varies between runs — the unchanged `v_q6k` kernel ran at P13 in one run and P7 in the next).
