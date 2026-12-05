#!/bin/zsh
# #1556: batched decode steps (BatchBench, ms per step) of Metal's single decode form beyond one wave, one variant per run, interleaved.
# Variants: "base" = the build's default; anything else is passed as SHARPLIGHT_ATTN_DECODE_WIDE=<target>,<keys> (experiment builds) or as
# a full env assignment (e.g. SHARPLIGHT_ATTN_DECODE_CFG=1024,128,64).
# usage: batch.sh <model.gguf> <label> <depths> <variants> [rounds] [slots] [sizes]
BB=$SHARPLIGHT_REPO/bench/BatchBench/bin/Release/net11.0/BatchBench.dll
M=$1; L=$2; DEPTHS=(${=3}); VARS=(${=4}); ROUNDS=${5:-1}; SLOTS=${6:-16}; SIZES=${7:-1,2,4,8,16}
for r in $(seq $ROUNDS); do
  for d in $DEPTHS; do
    for v in $VARS; do
      case $v in
        base) e=NOP=1 ;;
        *=*) e=$v ;;
        *) e=SHARPLIGHT_ATTN_DECODE_WIDE=$v ;;
      esac
      echo "### $L r=$r depth=$d $v load $(sysctl -n vm.loadavg | awk '{print $2}')"
      env $e dotnet $BB $M --provider metal --slots $SLOTS --ctx $((d + 512)) --depth $d --sizes $SIZES --modes greedy --reps 8 2>&1 | grep -E "^\| [0-9]|rror|xception"
    done
  done
done
