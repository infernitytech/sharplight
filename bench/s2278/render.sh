#!/bin/bash
# Re-renders docs/benchmarks/2278.md and its charts from bench/results/s2278/Mac-mini (#2278): bench/s2236/run.sh's MLX 4-bit rows
# of Qwen3-1.7B / 4B / 8B after group-64 weights load as q4_1_g64
# (OUT_DIR=bench/results/s2278/Mac-mini MODELS="qwen17b qwen4b qwen8b" ROWS=mlx-4bit bench/s2236/run.sh).
cd "$(dirname "$0")/../.." || exit 1
python3 bench/s2236/report.py bench/results/s2278/Mac-mini --md docs/benchmarks/2278.md --svg-dir docs/benchmarks/2278 \
  --heading "#2278: MLX 4-bit checkpoints at 4.5 bits per weight (q4_1_g64) against mlx-lm on the same file — Qwen3-1.7B / 4B / 8B, decode at depth 0 / 4K / 16K and prefill of 512 / 4K / 16K (Apple M6 Mac mini, 16 GB) (2026-12-08)" \
  --intro "Speed in **tokens per second** (longer bar = faster), one request at a time, on the Mac mini M6 (16 GB, Metal). Measured 2026-12-08, 06:26-06:58: Sharplight \`7931bb2e5\` (one binary for all runs; the result files written before that commit existed name its parent \`3e2ecb4ab\`), mlx-lm 0.32.3.dev12 on MLX 0.32.4. Both engines run the same mlx-community safetensors (affine 4-bit, group 64). Protocol and scripts: \`bench/s2236\` (docs/benchmarks/2236.md); every cell is the faster of two passes, for both engines alike. Raw results: \`bench/results/s2278/Mac-mini\`." \
  --intro "**Result.** With the group-64 weights kept at 4.5 bits per weight, decode at depth 0 is 1.05x / 1.05x / 1.23x of mlx-lm on Qwen3-1.7B / 4B / 8B (#2236: 0.94x / 0.95x / 0.91x; the 8B ratio owes part to a slower mlx-lm run, see [#2278.2](#22782-against-2236)), 512-token prefills stay at 1.14-1.22x, and perplexity is unchanged. Details: [#2278.1](#22781-what-changed)." \
  --notes bench/s2278/notes.md
