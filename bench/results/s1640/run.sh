#!/bin/bash
# #1640: Qwen3-8B-FP8 BatchBench, batch-invariant serving with the fixed K split on the sliced tensor-copy tiles (this change) against
# main's sliced gemm_fp8_native.cu tiles (SHARPLIGHT_FP8_TMA_SLICES=0), no split (SHARPLIGHT_BATCH_INVARIANT_GEMM_SPLIT=1) and the option off.
# Rounds alternate the configurations. run.sh <BatchBench dir> [rounds]
B=$1/BatchBench; R=${2:-2}
M=$HOME/models/hfsnap/Qwen3-8B-FP8
OUT=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1640
mkdir -p $OUT
declare -A CFG=(
  [off]=""
  [nosplit]="SHARPLIGHT_BATCH_INVARIANT=1 SHARPLIGHT_BATCH_INVARIANT_GEMM_SPLIT=1"
  [native]="SHARPLIGHT_BATCH_INVARIANT=1 SHARPLIGHT_FP8_TMA_SLICES=0"
  [tma]="SHARPLIGHT_BATCH_INVARIANT=1"
)
for r in $(seq 1 $R); do
  for c in off nosplit native tma; do
    env ${CFG[$c]} $B $M --provider cuda --slots 64 --ctx 2560 --sizes 1,4,16,64 --modes greedy --reps 30 > $OUT/decode_${c}_$r.txt 2>&1
    env ${CFG[$c]} $B $M --provider cuda --slots 16 --ctx 2560 --batch 2048 --mixed 0+512,0+2048,0+128x16 --modes greedy --reps 10 > $OUT/prompt_${c}_$r.txt 2>&1
    echo "round $r $c: $(grep -E '^\| *[0-9]+ \|' $OUT/decode_${c}_$r.txt | sed -E 's/.*\| ([0-9.]+) \/ ([0-9.]+), .*/\2/' | tr '\n' ' ')| $(grep -E '^\| 0 \|' $OUT/prompt_${c}_$r.txt | sed -E 's/.*\| ([0-9.]+) \/ ([0-9.]+), .*/\2/' | tr '\n' ' ')"
  done
done
