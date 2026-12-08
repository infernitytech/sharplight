Raw results of #2478 (docs/benchmarks/2478.md), Mac mini M6, 2026-12-08. Files: unsloth/Qwen3-4B-GGUF `Qwen3-4B-Q4_K_M.gguf`, and that
file through `llama-quantize --allow-requantize <in> <out> Q4_0` (llama.cpp b12774). Tools: bench/s2474, bench/s2465.

- `ab_<depth>.md`: `bench/s2465/ab.py <Q4_K_M gguf> <depth> 3 sums=SHARPLIGHT_MTL_MV_KQ_SUB=2 unorm=SHARPLIGHT_MTL_MV_KQ_SUB=3
  unorm_off=SHARPLIGHT_MTL_MV_KQ_SUB=4` (the rounds in run order, then the table).
- `q40_ab_<depth>.md`: the same on the Q4_0 file with `half=SHARPLIGHT_MTL_MV_Q4_HALF=1 unorm=SHARPLIGHT_MTL_MV_Q4_HALF=2` (depth 0 also
  `groups=SHARPLIGHT_MTL_MV_Q4_HALF=0`).
- `classes_kq<2|3|4>.out` / `.txt`: `bench/s2474/classes.sh` (klass.swift's phases, and their join with the power log) on the kernels
  dumped with `SHARPLIGHT_MTL_MV_KQ_SUB` 2, 3 and 4.
- `llama_bench.txt` (Q4_K_M, at the start and at the end of the session), `llama_bench_q4_0.txt`: `bench/s2474/llama_watt.sh`.
- `ppl_kq<2|3|4>.txt`, `ppl_q40_half<1|2>.txt`: `PplBench --provider metal --text wiki.test.raw --seq 512 --chunk 1 --tokens 1024` with
  the switch (the step-time lines cut). `logits_compare.txt`: `PplBench --compare` of their `--dump` files.
