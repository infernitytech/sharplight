#!/bin/bash
# Re-renders docs/benchmarks/2279.md and its charts from bench/results/s2279/Mac-mini (#2279): bench/s2236/run.sh's MLX 8-bit rows
# of Qwen3-1.7B / 4B / 8B and Gemma 4 E4B after affine 8-bit weights load as q8_1_g64 / q8_1b_g64
# (OUT_DIR=bench/results/s2279/Mac-mini ROWS=mlx-8bit bench/s2236/run.sh).
cd "$(dirname "$0")/../.." || exit 1
python3 bench/s2236/report.py bench/results/s2279/Mac-mini --md docs/benchmarks/2279.md --svg-dir docs/benchmarks/2279 \
  --heading "#2279: MLX 8-bit checkpoints at 8.5 bits per weight (q8_1_g64) against mlx-lm on the same file — Qwen3-1.7B / 4B / 8B and Gemma 4 E4B, decode at depth 0 / 4K / 16K and prefill of 512 / 4K / 16K (Apple M6 Mac mini, 16 GB) (2026-12-08)" \
  --intro "Speed in **tokens per second** (longer bar = faster), one request at a time, on the Mac mini M6 (16 GB, Metal). Measured 2026-12-08, 07:52-10:02: Sharplight \`734625d04\` (the result files name \`12a08a7c2\`, a documentation commit on top of it), mlx-lm 0.32.3.dev12 on MLX 0.32.4. Both engines run the same mlx-community safetensors (affine 8-bit, group 64). Protocol and scripts: \`bench/s2236\` (docs/benchmarks/2236.md); every cell is the faster of two passes, for both engines alike. Raw results: \`bench/results/s2279/Mac-mini\`." \
  --intro "**Result.** With the 8-bit weights kept at 8.5 bits per weight instead of decoded to BF16, decode is 1.03-1.10x of mlx-lm on the same file in every cell that is not memory-bound (#2236: 0.57-0.74x on Qwen3-1.7B / 4B), and Qwen3-8B-8bit and gemma-4-e4b-it-8bit, which did not fit the 16 GB machine as BF16, load and run all points. Perplexity is unchanged. Details: [#2279.1](#22791-what-changed)." \
  --notes bench/s2279/notes.md
