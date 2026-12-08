#!/bin/bash
# #2362: alternated step A/B of the gate's range fix-up in its own launch (A = this branch, B = SHARPLIGHT_F16_SLICES_RANGE_FIX=0, the
# f16_range_fixup launch after it), BatchBench greedy / sampled, 30 steps.
# usage (repository root): M=<gemma-4-E4B-it-FP8-dynamic> BB=<BatchBench> bench/results/s2362/ab.sh   ->  bench/results/s2362/ab/
O=bench/results/s2362/ab; mkdir -p $O
one() { R=$1; D=$2; tag=$3; shift 3; env "$@" $BB "$M" --provider cuda --slots $R --ctx $((D + 256)) --depth $D --sizes $R --modes greedy,sampled --reps 30 --text > $O/${tag}_r${R}.txt 2>&1; }
for round in 1 2 3; do
  for R in 16 64; do
    D=$([ $R = 16 ] && echo 4096 || echo 1792)
    one $R $D A$round X=1
    one $R $D B$round SHARPLIGHT_F16_SLICES_RANGE_FIX=0
  done
done
grep -H "^| [0-9]" $O/*.txt
