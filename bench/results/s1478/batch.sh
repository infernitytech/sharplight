#!/bin/zsh
# #1478: batched decode steps (BatchBench, ms per step) with the new single-form wave target (default) against the configured
# 1024 target (SHARPLIGHT_ATTN_DECODE_CFG=1024,128,64[,2]: the form before #1478), interleaved.
# usage: batch.sh <model.gguf> <label> <old-cfg> <depths> [rounds] [slots] [sizes]
BB=$SHARPLIGHT_REPO/bench/BatchBench/bin/Release/net11.0/BatchBench.dll
M=$1; L=$2; OLD=SHARPLIGHT_ATTN_DECODE_CFG=$3; DEPTHS=(${=4}); ROUNDS=${5:-1}; SLOTS=${6:-16}; SIZES=${7:-1,2,4,8,16}
for r in $(seq $ROUNDS); do
  for d in $DEPTHS; do
    for v in NEW=1 $OLD; do
      echo "### $L r=$r depth=$d $v load $(sysctl -n vm.loadavg | awk '{print $2}')"
      env $v dotnet $BB $M --provider metal --slots $SLOTS --ctx $((d + 512)) --depth $d --sizes $SIZES --modes greedy --reps 8 2>&1 | grep -E "^\| [0-9]|rror|xception"
    done
  done
done
