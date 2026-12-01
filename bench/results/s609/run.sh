#!/bin/bash
# benchmarks §280.4 (#609): the s509 sweep on the RTX PRO 4500 (82 SMs), two rounds, configurations in reversed order in round 2.
# FP8 models on the first GPU, bf16 models on the second (run in parallel; each GPU runs its configurations back to back).
# usage (repository root, after `dotnet build bench/BatchBench -c Release`): bench/results/s609/run.sh <out dir>
export DOTNET_ROOT=${DOTNET_ROOT:-~/.dotnet}
S=bench/results/s509/sweep.sh; O=${1:-bench/results/s609}; H=~/models/hfsnap
export SIZES=${SIZES:-1,2,3,4,8} REPS=${REPS:-100}
fp8_8b=("old:SHARPLIGHT_FP8_MATVEC_ROWS=0" "new:A=1" "two:SHARPLIGHT_FP8_MATVEC_ROWS=2" "three:SHARPLIGHT_FP8_MATVEC_ROWS=3")
fp8_14b=("old:SHARPLIGHT_FP8_MATVEC_ROWS=0" "new:A=1" "s2p0:SHARPLIGHT_FP8_MATVEC_ROWS=2,0" "s2p2:SHARPLIGHT_FP8_MATVEC_ROWS=2,2" "s4p0:SHARPLIGHT_FP8_MATVEC_ROWS=4,0" "s4p4:SHARPLIGHT_FP8_MATVEC_ROWS=4,4")
bf16=("old:A=1" "h20:SHARPLIGHT_HALF_MATVEC_ROWS=2,0" "h40:SHARPLIGHT_HALF_MATVEC_ROWS=4,0" "h44:SHARPLIGHT_HALF_MATVEC_ROWS=4,4")
rev() { local a=("$@"); for ((i=${#a[@]}-1; i>=0; i--)); do echo "${a[i]}"; done; }
for round in 1 2; do
  ord() { if [ $round = 1 ]; then printf '%s\n' "$@"; else rev "$@"; fi; }
  (
    echo "# round $round Qwen3-8B-FP8"; mapfile -t c < <(ord "${fp8_8b[@]}"); CUDA_VISIBLE_DEVICES=0 $S $H/Qwen3-8B-FP8 "${c[@]}"
    echo "# round $round Qwen3-14B-FP8"; mapfile -t c < <(ord "${fp8_14b[@]}"); CUDA_VISIBLE_DEVICES=0 $S $H/Qwen3-14B-FP8 "${c[@]}"
  ) >> $O/fp8.txt &
  (
    echo "# round $round Qwen2.5-1.5B-Instruct (bf16)"; mapfile -t c < <(ord "${bf16[@]}"); CUDA_VISIBLE_DEVICES=1 $S $H/Qwen2.5-1.5B-Instruct "${c[@]}"
    echo "# round $round Qwen3-8B (bf16)"; mapfile -t c < <(ord "${bf16[@]}"); CUDA_VISIBLE_DEVICES=1 $S $H/Qwen3-8B "${c[@]}"
  ) >> $O/bf16.txt &
  wait
done
