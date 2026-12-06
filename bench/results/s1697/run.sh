#!/bin/bash
# #1697: Qwen3-8B-FP8 BatchBench, batch-invariant serving with the E4M3 copies (the dual pair's QOUT store and the norm-written copy of
# q / k / v's input) against main's behaviour under the option (both off), each copy alone, and the option off. Rounds alternate the
# configurations; then one profiled 2,048-row prompt step per configuration. benchmarks/1697.md's first table ran with the store from 256 rows
# under the option (before BatchInvariantFp8StoreMinRows): reproduce it with SHARPLIGHT_FP8_QSTORE_MIN_ROWS=256 in qstore / both.
# run.sh <BatchBench dir> [rounds]
B=$1/BatchBench; R=${2:-3}
M=$HOME/models/hfsnap/Qwen3-8B-FP8
OUT=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1697
mkdir -p $OUT
declare -A CFG=(
  [off]=""
  [main]="SHARPLIGHT_BATCH_INVARIANT=1 SHARPLIGHT_BATCH_INVARIANT_FP8_QSTORE=0 SHARPLIGHT_BATCH_INVARIANT_FP8_NORM_COPY=0"
  [qstore]="SHARPLIGHT_BATCH_INVARIANT=1 SHARPLIGHT_BATCH_INVARIANT_FP8_NORM_COPY=0"
  [norm]="SHARPLIGHT_BATCH_INVARIANT=1 SHARPLIGHT_BATCH_INVARIANT_FP8_QSTORE=0"
  [both]="SHARPLIGHT_BATCH_INVARIANT=1"
)
NAMES="off main qstore norm both"
for r in $(seq 1 $R); do
  for c in $NAMES; do
    env ${CFG[$c]} $B $M --provider cuda --slots 64 --ctx 2560 --sizes 1,16,64 --modes greedy --reps 30 > $OUT/decode_${c}_$r.txt 2>&1
    env ${CFG[$c]} $B $M --provider cuda --slots 16 --ctx 2560 --batch 2048 --mixed 0+512,0+2048,0+128x16 --modes greedy --reps 10 > $OUT/prompt_${c}_$r.txt 2>&1
    echo "round $r $c: $(grep -E '^\| *[0-9]+ \|' $OUT/decode_${c}_$r.txt | sed -E 's/.*\| ([0-9.]+) \/ ([0-9.]+), .*/\2/' | tr '\n' ' ')| $(grep -E '^\| 0 \|' $OUT/prompt_${c}_$r.txt | sed -E 's/.*\| ([0-9.]+) \/ ([0-9.]+), .*/\2/' | tr '\n' ' ')"
  done
done
for c in $NAMES; do
  env ${CFG[$c]} $B $M --provider cuda --slots 16 --ctx 2560 --batch 2048 --mixed 0+2048 --modes greedy --reps 10 --profile 0 > $OUT/profile_${c}.txt 2>&1
done
