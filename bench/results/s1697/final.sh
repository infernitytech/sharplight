#!/bin/bash
# #1697: the store's crossover under batch-invariant serving (main's behaviour against the QOUT store from 256 rows, norm copy off) and the
# final default (both copies, the store from 1,536 rows) against main's behaviour; Qwen3-8B-FP8 prompt-only steps, rounds alternate.
# final.sh <BatchBench dir> [rounds]
B=$1/BatchBench; R=${2:-3}
M=$HOME/models/hfsnap/Qwen3-8B-FP8
OUT=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1697
mkdir -p $OUT
MAIN="SHARPLIGHT_BATCH_INVARIANT=1 SHARPLIGHT_BATCH_INVARIANT_FP8_QSTORE=0 SHARPLIGHT_BATCH_INVARIANT_FP8_NORM_COPY=0"
declare -A CFG=(
  [main]="$MAIN"
  [qstore256]="SHARPLIGHT_BATCH_INVARIANT=1 SHARPLIGHT_BATCH_INVARIANT_FP8_NORM_COPY=0 SHARPLIGHT_FP8_QSTORE_MIN_ROWS=256"
  [final]="SHARPLIGHT_BATCH_INVARIANT=1"
)
for r in $(seq 1 $R); do
  for c in main qstore256 final; do
    env ${CFG[$c]} $B $M --provider cuda --slots 16 --ctx 2560 --batch 2048 --mixed 0+512,0+768,0+1024,0+1280,0+1536,0+1792,0+2048,0+128x16 --modes greedy --reps 10 > $OUT/final_${c}_$r.txt 2>&1
    echo "round $r $c: $(grep -E '^\| 0 \|' $OUT/final_${c}_$r.txt | sed -E 's/.*\| ([0-9.]+) \/ ([0-9.]+), .*/\2/' | tr '\n' ' ')"
  done
done
