#!/bin/bash
# benchmarks #619: the new default (`rule`) against the skinny GEMM (`old` = SHARPLIGHT_HALF_MATVEC_ROWS=0) on the RTX PRO 6000, two rounds, reversed in round 2.
# usage (repository root): B=<BatchBench> bench/results/s619/confirm.sh <out dir>
S=bench/results/s509/sweep.sh; O=${1:-bench/results/s619}; H=~/models/hf
export SIZES=${SIZES:-1,2,3,4,8} REPS=${REPS:-100}
for m in Qwen2.5-1.5B-Instruct Qwen3-8B Qwen3-14B; do
  echo "# round 1 $m (bf16)"; $S $H/$m "old:SHARPLIGHT_HALF_MATVEC_ROWS=0" "rule:A=1"
  echo "# round 2 $m (bf16)"; $S $H/$m "rule:A=1" "old:SHARPLIGHT_HALF_MATVEC_ROWS=0"
done >> $O/confirm.txt
