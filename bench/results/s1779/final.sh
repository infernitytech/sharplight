#!/bin/bash
# #1779: Qwen3-8B-FP8 BatchBench prompt-only steps, the new default (store at the steps Fp8StoreServes selects) against main's start
# (SHARPLIGHT_FP8_QSTORE_MIN_ROWS=256: every step from 256 rows) and no store (0), alternating rounds; prints wall medians.
# final.sh <BatchBench dir> [rounds] [rows list]
B=$1/BatchBench; R=${2:-3}; ROWS=${3:-128,192,256,384,512,640,768,1024,1152,1408,2048}
M=$HOME/models/hfsnap/Qwen3-8B-FP8
OUT=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1779-final
mkdir -p $OUT
MIX=$(echo $ROWS | sed -E 's/([0-9]+)/0+\1/g')
declare -A CFG=([new]="" [main]="SHARPLIGHT_FP8_QSTORE_MIN_ROWS=256" [off]="SHARPLIGHT_FP8_QSTORE_MIN_ROWS=0")
for r in $(seq 1 $R); do
  for c in new main off; do
    env ${CFG[$c]} $B $M --provider cuda --slots 16 --ctx 2560 --batch 2048 --mixed $MIX --modes greedy --reps 10 > $OUT/prompt_${c}_$r.txt 2>&1
    echo "round $r $c: $(grep -E '^\| 0 \|' $OUT/prompt_${c}_$r.txt | sed -E 's/.*\| ([0-9.]+) \/ ([0-9.]+), .*/\2/' | tr '\n' ' ')"
  done
done
