# #791 raw data: gemm_cm2 part-filled token tiles (`GEMM_SKIP`) on the RTX 5090 (170 SMs, CUDA)

- `run_tile.sh` / `tile_*`: end to end, `sharplight <gguf> --provider cuda --bench N --ctx N+256`, prefill best and median of 5, 3 rounds,
  order rotated; `old` = `SHARPLIGHT_GEMM_SKIP=0` (plain kernel, old split: main before #791), `def` = the defaults. `tile_qwen3-8b_*` /
  `tile_mistral-7b_*`: the build where every part-filled batch took the deeper split; `tile_*-fill_*` (224 / 240 / 248): the final rule
  (deeper split only for last tiles of at most 96 rows). Qwen3-8B Q4_K_M (Qwen/Qwen3-8B-GGUF), Mistral-7B-Instruct-v0.3 Q4_K_M
  (bartowski). `summary.txt` = `python3 summarize.py`.
- `kernel_split_sweep.sh` / `kernel_split_sweep.txt`: `SHARPLIGHT_CUDA_PROFILE=1`, min µs of the Q6_K [12288 → 4096] split-K gemm_cm2 launch
  (Qwen3-8B ffn_down) and the total of the split-K reductions, interleaved `GEMM_SKIP` kernel: `SHARPLIGHT_GEMM_SKIP=0`, the skip kernel
  with the default split (`X=1`), and with the split forced to 8 / 16 / 32 for part-filled batches through a temporary `EXP791_SPLIT`
  hook (not in the final code). The `GPU time` column of single runs is noisy (one-off 90-380 ms outliers).
- `kernel_wave_sweep_contiguous.txt`: the first kernel form (fragments contiguous per warp row, forced on every gemm_cm2 through
  `SHARPLIGHT_GEMM_MACROS=GEMM_SKIP=1`), deeper splits through `SHARPLIGHT_GEMM_WAVE`; at 192 rows it skipped nothing useful (warp row 0
  stayed full), which led to the interleaved rows.
