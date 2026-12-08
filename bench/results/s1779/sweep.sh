#!/bin/bash
# #1779: Qwen3-8B-FP8 BatchBench prompt-only steps, the dual gate / up pair's E4M3 store (QOUT) from NativeGemmMinRows rows ("store",
# SHARPLIGHT_FP8_QSTORE_MIN_ROWS=1) against no store (SHARPLIGHT_FP8_QSTORE_MIN_ROWS=0), alternating rounds; prints wall medians.
# sweep.sh <BatchBench dir> [rounds] [rows list]
B=$1/BatchBench; R=${2:-3}; ROWS=${3:-256,384,512,640,768,896,1024,1152,1280,1536,2048}
M=$HOME/models/hfsnap/Qwen3-8B-FP8
OUT=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1779
mkdir -p $OUT
MIX=$(echo $ROWS | sed -E 's/([0-9]+)/0+\1/g')
for r in $(seq 1 $R); do
  for c in store off; do
    v=1; [ $c = off ] && v=0
    SHARPLIGHT_FP8_QSTORE_MIN_ROWS=$v $B $M --provider cuda --slots 16 --ctx 2560 --batch 2048 --mixed $MIX --modes greedy --reps 10 > $OUT/prompt_${c}_$r.txt 2>&1
    echo "round $r $c: $(grep -E '^\| 0 \|' $OUT/prompt_${c}_$r.txt | sed -E 's/.*\| ([0-9.]+) \/ ([0-9.]+), .*/\2/' | tr '\n' ' ')"
  done
done
