Raw results of #2474 (docs/benchmarks/2474.md), Mac mini M6, 2026-12-08, unsloth/Qwen3-4B-GGUF `Qwen3-4B-Q4_K_M.gguf`. Tools: bench/s2474, bench/s2465.

- `ab_<depth>.md` / `.log`: `bench/s2465/ab.py <gguf> <depth> 3 groups=SHARPLIGHT_MTL_MV_KQ_SUB=0 runs=SHARPLIGHT_MTL_MV_KQ_SUB=1 sums=` (the table
  and the rounds in run order), on the committed kernels.
- `ab_variants_0.md` / `.log`: the same at depth 0 on an intermediate build with the step sizes as macros: there `sums` had Q6_K steps of
  32 weights, `sums_q6x16` is the committed form (Q4_K and Q6_K steps of 16 weights), `sums_q4x32` had Q4_K steps of 32 weights.
- `profile_kq<0|1|2>.txt`: per launch class of a decode step, `SHARPLIGHT_MTL_PROFILE=1` over 64 steps (ms per step, launches, fastest launch).
- `classes_kq<0|1|2>.out` / `.txt`: `bench/s2474/classes.sh` (klass.swift's phases, and their join with the power log) on the kernels
  dumped with `SHARPLIGHT_MTL_MV_KQ_SUB` 0, 1 and 2.
- `llama_bench.txt`: `bench/s2474/llama_watt.sh` (llama.cpp b12774).
- `ppl_kq<0|1|2>.txt`: `PplBench --provider metal --text wiki.test.raw --seq 512 --chunk 1 --tokens 1024` (the step-time lines cut).
