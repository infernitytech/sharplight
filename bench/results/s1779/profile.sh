#!/bin/bash
# #1779: one profiled prompt-only step per row count, store from NativeGemmMinRows rows against no store; keeps the gate / up dual's
# and quantize_fp8's lines. profile.sh <BatchBench dir> [rows list]
B=$1/BatchBench; ROWS=${2:-512 640 768 896 1024 1152 1280 1536 2048}
M=$HOME/models/hfsnap/Qwen3-8B-FP8
OUT=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1779
mkdir -p $OUT
for rows in $ROWS; do
  for c in store off; do
    v=1; [ $c = off ] && v=0
    SHARPLIGHT_FP8_QSTORE_MIN_ROWS=$v $B $M --provider cuda --slots 16 --ctx 2560 --batch 2048 --mixed 0+$rows --modes greedy --reps 10 --profile 0 > $OUT/profile_${c}_$rows.txt 2>&1
  done
done
