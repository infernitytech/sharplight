#!/bin/bash
# #2412: mlx-lm's affine 6-bit checkpoints on Metal (Mac mini M6), bench/s2236's protocol on the mlx-6bit rows of its models.tsv:
#   q6/  Sharplight reading them as q6_1_g64 (#2409, the default) and mlx-lm on the same file
#   q8/  Sharplight reading them as q8_1_g64 (SHARPLIGHT_MLX_Q6=0, #2279's read)
# Per model both runs back to back (two passes each, quality gate), then the checkpoint is deleted.
# usage: bench/s2412/run.sh     env: MODELS (qwen4b qwen8b), OUT (bench/results/s2412/<host>), and bench/s2236/run.sh's
# Report: bench/s2412/render.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=${OUT:-$HERE/../results/s2412/$(hostname -s)}
for m in ${MODELS:-qwen4b qwen8b}; do
  MODELS=$m ROWS=mlx-6bit ENGINES="sharplight-metal mlx-metal" OUT_DIR=$OUT/q6 DELETE_AFTER=0 "$HERE/../s2236/run.sh"
  MODELS=$m ROWS=mlx-6bit ENGINES=sharplight-metal OUT_DIR=$OUT/q8 SHARPLIGHT_MLX_Q6=0 DELETE_AFTER=${DELETE_AFTER:-1} "$HERE/../s2236/run.sh"
done
