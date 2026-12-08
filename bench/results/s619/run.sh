#!/bin/bash
# benchmarks/619.md: the s509 sweep of 16-bit weights on the RTX PRO 6000 (188 SMs), ROUNDS rounds (2), configurations in reversed order every second round.
# BatchBench lives in sharplight-server: dotnet build bench/BatchBench -c Release -p:SharplightSource=local (from the sharplight-server checkout).
# usage (repository root): B=<BatchBench> bench/results/s619/run.sh <out dir> [model ...]   (models default: Qwen2.5-1.5B-Instruct, Qwen3-8B, Qwen3-14B under ~/models/hf)
export DOTNET_ROOT=${DOTNET_ROOT:-~/.dotnet}
S=bench/results/s509/sweep.sh; O=${1:-bench/results/s619}; shift; H=~/models/hf
export SIZES=${SIZES:-1,2,3,4,8} REPS=${REPS:-100}
models=("$@"); [ ${#models[@]} = 0 ] && models=(Qwen2.5-1.5B-Instruct Qwen3-8B Qwen3-14B)
cfgs=("old:SHARPLIGHT_HALF_MATVEC_ROWS=0" "h20:SHARPLIGHT_HALF_MATVEC_ROWS=2,0" "h22:SHARPLIGHT_HALF_MATVEC_ROWS=2,2" "h40:SHARPLIGHT_HALF_MATVEC_ROWS=4,0" "h44:SHARPLIGHT_HALF_MATVEC_ROWS=4,4")
for m in "${models[@]}"; do
  for round in $(seq 1 ${ROUNDS:-2}); do
    if [ $((round % 2)) = 1 ]; then c=("${cfgs[@]}"); else mapfile -t c < <(printf '%s\n' "${cfgs[@]}" | tac); fi
    echo "# round $round $m (bf16)"; $S $H/$m "${c[@]}"
  done >> $O/${OUT:-bf16.txt}
done
