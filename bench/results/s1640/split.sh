#!/bin/bash
# #1640: decode steps of Qwen3-8B-FP8 under batch-invariant serving with the split capped (SHARPLIGHT_BATCH_INVARIANT_GEMM_SPLIT=n) and the
# split launch's row limit (SHARPLIGHT_BATCH_INVARIANT_FP8_LAUNCH_ROWS=n) varied: the split rule's choice on the RTX 5090's 170 SMs.
# split.sh <BatchBench dir> [rounds]
B=$1/BatchBench; R=${2:-2}
M=$HOME/models/hfsnap/Qwen3-8B-FP8
OUT=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1640
mkdir -p $OUT
for r in $(seq 1 $R); do
  for cap in 1 2 4 8 32; do
    for launch in 16 0; do
      [ $cap = 1 ] && [ $launch = 0 ] && continue
      f=$OUT/split_${cap}_${launch}_$r.txt
      SHARPLIGHT_BATCH_INVARIANT=1 SHARPLIGHT_BATCH_INVARIANT_GEMM_SPLIT=$cap SHARPLIGHT_BATCH_INVARIANT_FP8_LAUNCH_ROWS=$launch \
        $B $M --provider cuda --slots 64 --ctx 2560 --sizes 1,4,16,32,64 --modes greedy --reps 30 > $f 2>&1
      echo "round $r cap $cap launch $launch: $(grep -E '^\| *[0-9]+ \|' $f | sed -E 's/.*\| ([0-9.]+) \/ ([0-9.]+), .*/\2/' | tr '\n' ' ')"
    done
  done
done
