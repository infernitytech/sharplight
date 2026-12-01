# §282 raw data (#461): Q4_K / Q5_K int8 MMA GEMM at 66-224 tokens on the 82-SM RTX PRO 4500

All runs: `sharplight <gguf> --provider cuda --bench N --ctx N+256`, prefill best and median of 5, 3 rounds with the order rotated, one
GPU per model (`CUDA_VISIBLE_DEVICES`), Qwen3-8B Q4_K_M and Mistral-7B-Instruct-v0.3 Q4_K_M (bartowski). `summary.txt` = `python3 summarize.py`.

- `e2e_*`: `run_e2e.sh` (copy of s223's), LENS="66 72 80 88 96": `old` = `SHARPLIGHT_NATIVE_MMQ_MIN_ROWS=256 SHARPLIGHT_NATIVE_MMQ_FORMATS=q4_k,q5_k,q8_0`,
  `new` = the defaults (65 rows on 82 SMs).
- `bm_qwen3-8b_*`: `run_bm.sh`, the defaults against `SHARPLIGHT_NATIVE_MMQ_BM=64` (64-row tiles for every batch), build before the tile rule.
- `tile_*`: `run_tile.sh`, the final build (64-row tiles for Q4_K / Q5_K at 129-192 rows) as `def` against `SHARPLIGHT_NATIVE_MMQ_BM=128`
  (the rule before) and `=64`.
- `probe_qwen3-8b.txt`: one-shot probe of old / new / 64-row tiles at 96-256; `prof_qwen3-8b_{128,144}.txt`: `SHARPLIGHT_CUDA_PROFILE=1`
  at 128 and 144 tokens (the int8 GEMM's two 128-row tiles at 144).
- `oob/`: the first Mistral runs, taken while `--bench` drew prompt ids from [1000, 50000) beyond Mistral's 32768-token vocabulary: the
  embedding gather read past its table and ~30 % of runs died with CUDA error 700 (`sanitizer_mistral-7b_72.txt`: compute-sanitizer memcheck,
  `gather` out of bounds). Kept for reference only; the CLI now clamps the range to the vocabulary.
