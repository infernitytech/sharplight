#!/bin/bash
# benchmarks §283 (#510): BatchBench greedy steps and SpecBench k = 0/1/3 on Vulkan, SHARPLIGHT_MV_XSUM=0 (old) against the default (new), one build,
# order swapped per round. From the repository root after building bench/BatchBench and bench/SpecBench; SHARPLIGHT_VK_DEVICES pins the GPU.
# Since #794 BatchBench's multi-sequence steps take the plain kernels unless SHARPLIGHT_ROW_INVARIANT_STEPS=0 is set: use bench/results/s616/run.sh (#616, §355).
# usage: ROUNDS=4 run.sh <out dir> "<label>:<model>:<extra args>" ...   ("8b"-labels run BatchBench only)
BB=bench/BatchBench/bin/Release/net11.0/BatchBench; SB=bench/SpecBench/bin/Release/net11.0/SpecBench
OUT=$1; shift
for r in $(seq 1 ${ROUNDS:-4}); do
  order="old new"; [ $((r % 2)) = 0 ] && order="new old"
  for spec in "$@"; do
    IFS=: read -r label model extra <<< "$spec"
    for v in $order; do
      t=""; [ $v = old ] && t="--toggle SHARPLIGHT_MV_XSUM=0"
      s=$($BB $model --slots 4 --ctx 2048 --modes greedy --sizes 1,2,3,4 --reps 100 --provider vulkan $extra --toggle SHARPLIGHT_ROW_INVARIANT=4 $t 2>&1 | grep '^| [0-9]' | awk -F'|' '{print $2 ":" $5}' | sed 's/; mean.*//' | tr '\n' ' ')
      echo "steps r$r $label $v $s"
    done
    case $label in 8b*) continue;; esac
    for v in $order; do
      t=""; [ $v = old ] && t="--toggle SHARPLIGHT_MV_XSUM=0"
      $SB $model --provider vulkan --drafts 0,1,3 --depths 47 $extra $t > $OUT/spec-$label-$v-r$r.txt 2>&1
      echo "== r$r $label $v"; grep 'tg median' $OUT/spec-$label-$v-r$r.txt
    done
  done
done
