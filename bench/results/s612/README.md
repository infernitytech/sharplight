# §297 raw data (#612): part-filled token tiles of the int8 MMA GEMM (`MQN_SKIP`) on the 82-SM RTX PRO 4500

End to end: `sharplight <gguf> --provider cuda --bench N --ctx N+256`, prefill best and median of 5, 3 rounds with the order rotated
(`run_tile.sh`), Qwen3-8B Q4_K_M and Mistral-7B-Instruct-v0.3 Q4_K_M. `summary.txt` = `python3 summarize.py` (pairs `a:b` as arguments).

- `tile_{qwen3-8b,mistral-7b}_*`: built before the full-tile variants (`NativeMmqSkip`) and before the rule change, so
  `old` = `SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_SKIP=0` (the kernel as on main, with #461's 64-row tiles at 129-192 rows: main's behaviour),
  `def` = the skipping kernel with #461's rule, `bm128` = the skipping kernel with 128-row tiles (`SHARPLIGHT_NATIVE_MMQ_BM=128`,
  the new default above 64 rows).
- `tile_final-qwen3-8b_*`: the final build: `old` = `MQN_SKIP=0` everywhere, `def` = the defaults (skipping kernel for part-filled tiles,
  `MQN_SKIP=0` variants for row counts of whole tiles).
- `harness_sweep.sh` / `harness_sweep.txt`: `bench/s216_mmq/bench_mmq.cu` (nvcc, sm_120, L2 flushed, min of 20) on main's kernel
  (`MAIN=<abs path>`) against the new one (`NEW=<abs path>`) per format (Q4_K / Q5_K / Q6_K / Q8_0R), single / dual / split-K / Y8 /
  staged / multi forms and 40-200 rows: every output hash is equal (`SAME`). `hb.sh` builds and runs one harness binary.
