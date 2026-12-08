Raw results of #2465 (docs/benchmarks/2465.md), Mac mini M6, 2026-12-08, mlx-community/Qwen3-4B-4bit. Tools: bench/s2465.

- `ab_<depth>.md` / `.log`: `ab.py <model> <depth> 3 groups=SHARPLIGHT_MTL_MV_G64_SUB=0 runs=SHARPLIGHT_MTL_MV_G64_SUB=1 sums=` (the table and the
  rounds in run order).
- `classes_<form>.out` / `.txt`: `classes.sh` (klass.swift's phases, and their join with the power log) on the kernels dumped with
  `MV_G64_SUB` unset (`base`), 1 (`sub1`) and 2 (`sub2`).
- `mlx_decode.out`: `bench/s2445/mlx_decode.py --tg 0,4096,16384 --power`, run right after the A/Bs.
- `q4_k_m.txt`: `watt.sh` on unsloth/Qwen3-4B-GGUF Q4_K_M at depth 0 and 16,384; `llama_bench_q4_k_m.txt`: llama.cpp b12774
  `llama-bench -p 0 -n 512 -r 3 -ngl 99 -fa 1` on the same file with the mean of the power samples taken while the GPU was >= 99 % active.
- `levers.txt`: the single runs of the layout switches (one `watt.sh` run each, depth 0).
