Raw results of #2486 (docs/benchmarks/2486.md), Mac mini M6, 2026-12-09. Files: `mlx-community/Qwen3-4B-8bit` / `-6bit`. Tools:
bench/s2465, bench/s2486, bench/s2445.

- `ab_<bits>bit_<depth>.md`: `QUIET=85 bench/s2465/ab.py <model> <depth> 3 groups=SHARPLIGHT_MTL_MV_G64B_SUB=0
  unorm8=SHARPLIGHT_MTL_MV_G64B_SUB=1 unorm16=SHARPLIGHT_MTL_MV_G64B_SUB=2` (the rounds in run order, then the table; `STEPS=64` at
  depth 16,384).
- `classes_<bits>bit_sub<0|1|2>.out` / `.txt`: `bench/s2486/classes.sh <dump dir> <label> <8|6>` (klass.swift's phases, and their join
  with the power log) on the kernels dumped with `SHARPLIGHT_MTL_MV_G64B_SUB` 0, 1 and 2. `classes_6bit_sub<n>_first.*`: the first
  6-bit series, whose unorm loops were disturbed (GPU idle 0.4-0.8 ms between command buffers); the files without `_first` are its repeat.
- `mlx_<bits>bit.txt`: `bench/s2445/mlx_decode.py <model> --tg 0,4096,16384 --power <log>`.
- `ppl_<bits>bit_sub<0|1|2>.txt`: `PplBench --provider metal --text wiki.test.raw --seq 512 --chunk 1 --tokens 1024` with the switch
  (the step-time lines cut). `logits_compare.txt`: `PplBench --compare` of their `--dump` files.
