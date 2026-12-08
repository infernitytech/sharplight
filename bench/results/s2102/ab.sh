#!/bin/bash
# #2102: alternated step A/B of the fused logit soft cap (A = this branch, B = the switches off), BatchBench greedy / sampled, 30 steps.
# usage (repository root): M=<gemma-4-E4B-it-FP8-dynamic> BB=<BatchBench> bench/results/s2102/ab.sh   ->  bench/results/s2102/ab/
O=bench/results/s2102/ab; mkdir -p $O
one() { R=$1; D=$2; tag=$3; shift 3; env "$@" $BB "$M" --provider cuda --slots $R --ctx $((D + 256)) --depth $D --sizes $R --modes greedy,sampled --reps 30 --text > $O/${tag}_r${R}.txt 2>&1; }
for round in 1 2 3; do
  one 16 4096 A$round X=1
  one 16 4096 B$round SHARPLIGHT_SKINNY_INTDOT_EPILOGUE=0
  # 64 rows on the Slang int8 GEMM (the RTX 5090's LM-head path; the RTX 4090 runs the hand-written one, which already applied the cap)
  one 64 1792 A$round SHARPLIGHT_NATIVE_MMQ_MIN_ROWS=128
  one 64 1792 B$round SHARPLIGHT_NATIVE_MMQ_MIN_ROWS=128 SHARPLIGHT_MMQ_CUDA_EPILOGUE=0
done
grep -H "^| [0-9]" $O/*.txt
