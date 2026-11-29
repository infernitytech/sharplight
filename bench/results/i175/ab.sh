#!/bin/bash
# Alternated full-step A/B of the Q8_0 int-dot matvec at 2-8 rows (#175; BatchBench, 16 slots, greedy, 20 reps, GPU min per step).
# Variants: default = no switch; cap2 = SHARPLIGHT_MMVQ_MAX_ROWS=2 (3-8 rows on the direct skinny GEMM); cap8 = the int-dot matvec up
# to 8 rows; cap8shared = cap8 with SHARPLIGHT_MMVQ_CUDA_ROWS=0 (CUDA's int-dot matvec with several weight rows per workgroup, the
# layout before #4 / benchmarks §137, which #152's §129.6 numbers ran). The shared variant only differs on CUDA.
# usage: ab.sh <model> <tag> <rounds> <out> [sizes]   (run from the repository root; set SHARPLIGHT_VK_DEVICES to your GPU)
M=$1; TAG=$2; R=$3; OUT=$4; S=${5:-2,3,4,5,8}
BB=bench/BatchBench/bin/Release/net11.0/BatchBench
declare -A ENV=([default]="" [cap2]="SHARPLIGHT_MMVQ_MAX_ROWS=2" [cap8]="SHARPLIGHT_MMVQ_MAX_ROWS=8"
  [cap8shared]="SHARPLIGHT_MMVQ_MAX_ROWS=8 SHARPLIGHT_MMVQ_CUDA_ROWS=0")
for r in $(seq 1 $R); do
  for p in cuda vulkan; do
    for v in default cap2 cap8 cap8shared; do
      [ $p = vulkan ] && [ $v = cap8shared ] && continue
      echo "=== $TAG round $r $p $v" >> $OUT
      env ${ENV[$v]} $BB $M --provider $p --slots 16 --ctx ${CTX:-1024} --modes greedy --sizes $S --reps 20 2>&1 | grep -E '^\| [0-9]+ ' >> $OUT
    done
  done
done
