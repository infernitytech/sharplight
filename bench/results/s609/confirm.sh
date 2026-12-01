#!/bin/bash
# benchmarks §280.4 (#609): the default rule after #609 against the skinny GEMM, two rounds in swapped order (FP8 on the first GPU, bf16 on the second).
export DOTNET_ROOT=${DOTNET_ROOT:-~/.dotnet}
S=bench/results/s509/sweep.sh; O=${1:-bench/results/s609}; H=~/models/hfsnap
export SIZES=${SIZES:-1,2,3,4,8} REPS=${REPS:-100}
for round in 1 2; do
  if [ $round = 1 ]; then f=("old:SHARPLIGHT_FP8_MATVEC_ROWS=0" "rule:A=1"); h=("old:SHARPLIGHT_HALF_MATVEC_ROWS=0" "rule:A=1");
  else f=("rule:A=1" "old:SHARPLIGHT_FP8_MATVEC_ROWS=0"); h=("rule:A=1" "old:SHARPLIGHT_HALF_MATVEC_ROWS=0"); fi
  ( echo "# round $round Qwen3-14B-FP8"; CUDA_VISIBLE_DEVICES=0 $S $H/Qwen3-14B-FP8 "${f[@]}"
    echo "# round $round Qwen3-8B-FP8"; CUDA_VISIBLE_DEVICES=0 $S $H/Qwen3-8B-FP8 "${f[@]}" ) >> $O/confirm-fp8.txt &
  ( echo "# round $round Qwen2.5-1.5B-Instruct (bf16)"; CUDA_VISIBLE_DEVICES=1 $S $H/Qwen2.5-1.5B-Instruct "${h[@]}"
    echo "# round $round Qwen3-8B (bf16)"; CUDA_VISIBLE_DEVICES=1 $S $H/Qwen3-8B "${h[@]}" ) >> $O/confirm-bf16.txt &
  wait
done
