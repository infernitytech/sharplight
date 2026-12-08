Raw results of #2435 (docs/benchmarks/2435.md), Mac mini M6, 2026-12-08, Sharplight 2a60ea7ce + the #2435 change (483e6b758).

- `first/`: the 16K prefill of Qwen3-4B before the change with `SHARPLIGHT_MTL_CB_LOG=1` (`.cb.err`, read with bench/s2435/cb_passes.py) and
  the GPU power log beside it (`.pw`, bench/s2435/gpu_power.c --states); mlx-lm's consecutive prefills (bench/s2318/mlx_reps.py) with theirs.
- `profile/`: bench/s2236/sharplight_profile.sh at 2,048 tokens, Qwen3-8B / 4B / 1.7B before and after, and the old tile index with groups of 16.
- `tg_order.txt`: bench/s2435/tg_order.swift on 40 x 16, 64 x 16 and 16 x 64 grids.
- `ab/`: bench/s2435/ab.sh, COOL=0, 2 rounds: `q4b_hot` / `q8b_hot` before the change, `q4b_new` / `q8b_new` after (`.out` engine output,
  `.err` command buffer log, `.pw` GPU power, `mem.tsv`).
- `run/`: bench/s2236/run.sh, MODELS="qwen17b qwen4b qwen8b" ROWS=mlx-4bit, after the change, two passes and the quality gate;
  `gpu_power.txt` is the power log of the whole run (1 s samples). The first Sharplight file's header names 2a60ea7ce: the run started
  before the commit, on the same binaries.
