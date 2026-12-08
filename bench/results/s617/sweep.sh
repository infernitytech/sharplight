#!/bin/bash
# benchmarks #617: BatchBench greedy steps of plain compiles on Vulkan (NVIDIA Blackwell, subgroup_sum_tree) with block-scaled FP8 rows forced onto
# the f32 split-K matvec (SHARPLIGHT_FP8_MATVEC_ROWS=single,dual) against the skinny GEMM (=0). Configurations interleaved, order reversed every round.
# BatchBench lives in sharplight-server: dotnet build bench/BatchBench -c Release -p:SharplightSource=local (from the sharplight-server checkout).
# usage: B=<BatchBench> ROUNDS=2 sweep.sh <model> "<label>:<single,dual>" ...
B=${B:?BatchBench path}
M=$1; shift
for r in $(seq 1 ${ROUNDS:-2}); do
  cfgs=("$@"); [ $((r % 2)) = 0 ] && cfgs=($(printf '%s\n' "$@" | tac))
  for cfg in "${cfgs[@]}"; do
    label=${cfg%%:*}; rows=${cfg#*:}
    s=$(SHARPLIGHT_VK_DEVICES=${SHARPLIGHT_VK_DEVICES:-0} $B $M --slots ${SLOTS:-8} --ctx 2048 --modes greedy --sizes ${SIZES:-1,2,3,4} --reps ${REPS:-100} --provider vulkan --toggle SHARPLIGHT_FP8_MATVEC_ROWS=$rows 2>&1 | grep '^| [0-9]' | awk -F'|' '{print $2 ":" $5}' | sed 's/; mean.*//' | tr '\n' ' ')
    echo "r$r $label $s"
  done
done
