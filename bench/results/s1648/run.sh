#!/bin/bash
# #1648: Qwen3-8B-FP8 BatchBench, batch-invariant serving with the residual add in the FP8 prompt tiles' store (this change) against
# main's behaviour (the norm adds: SHARPLIGHT_RESIDUAL_GEMM=0 under the option) and the option off. Rounds alternate the configurations.
# run.sh <BatchBench dir> [rounds]
B=$1/BatchBench; R=${2:-3}
M=$HOME/models/hfsnap/Qwen3-8B-FP8
OUT=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1648
mkdir -p $OUT
declare -A CFG=(
  [off]=""
  [main]="SHARPLIGHT_BATCH_INVARIANT=1 SHARPLIGHT_RESIDUAL_GEMM=0"
  [res]="SHARPLIGHT_BATCH_INVARIANT=1"
)
for r in $(seq 1 $R); do
  for c in off main res; do
    env ${CFG[$c]} $B $M --provider cuda --slots 64 --ctx 2560 --sizes 1,16,64 --modes greedy --reps 30 > $OUT/decode_${c}_$r.txt 2>&1
    env ${CFG[$c]} $B $M --provider cuda --slots 16 --ctx 2560 --batch 2048 --mixed 0+512,0+2048,0+128x16 --modes greedy --reps 10 > $OUT/prompt_${c}_$r.txt 2>&1
    echo "round $r $c: $(grep -E '^\| *[0-9]+ \|' $OUT/decode_${c}_$r.txt | sed -E 's/.*\| ([0-9.]+) \/ ([0-9.]+), .*/\2/' | tr '\n' ' ')| $(grep -E '^\| 0 \|' $OUT/prompt_${c}_$r.txt | sed -E 's/.*\| ([0-9.]+) \/ ([0-9.]+), .*/\2/' | tr '\n' ' ')"
  done
done
