#!/bin/bash
# benchmarks §377 (#616): §283's A/B (bench/results/s510/run.sh) on the RTX 4090. SHARPLIGHT_MV_XSUM=0 (old) against =1 (new), one build,
# order swapped per round. BatchBench needs SHARPLIGHT_ROW_INVARIANT_STEPS=0 since #794: its multi-sequence greedy steps are not speculative,
# so they otherwise take the plain compile's kernels (skinny GEMM / int-dot matvec), never matvec_sk's row-invariant buckets.
# SpecBench runs prompt-lookup drafts (--method ngram): real verification steps without an MTP head.
# From the repository root after building bench/BatchBench and bench/SpecBench; SHARPLIGHT_VK_DEVICES pins the GPU.
# usage: ROUNDS=3 run.sh <out dir> "<label>:<model>:<extra args>" ...
BB=bench/BatchBench/bin/Release/net11.0/BatchBench; SB=bench/SpecBench/bin/Release/net11.0/SpecBench
OUT=$1; shift
for r in $(seq 1 ${ROUNDS:-3}); do
  order="old new"; [ $((r % 2)) = 0 ] && order="new old"
  for spec in "$@"; do
    IFS=: read -r label model extra <<< "$spec"
    for v in $order; do
      x=1; [ $v = old ] && x=0
      s=$($BB $model --slots 4 --ctx 2048 --modes greedy --sizes 1,2,3,4 --reps 100 --provider vulkan $extra --toggle SHARPLIGHT_ROW_INVARIANT=4 --toggle SHARPLIGHT_ROW_INVARIANT_STEPS=0 --toggle SHARPLIGHT_MV_XSUM=$x 2>&1 | grep '^| [0-9]' | awk -F'|' '{print $2 ":" $5}' | sed 's/; mean.*//' | tr '\n' ' ')
      echo "steps r$r $label $v $s"
    done
    for v in $order; do
      x=1; [ $v = old ] && x=0
      $SB $model --provider vulkan --method ngram --drafts 0,3 --depths 47 $extra --toggle SHARPLIGHT_MV_XSUM=$x > $OUT/spec-$label-$v-r$r.txt 2>&1
      echo "== r$r $label $v"; grep 'tg median' $OUT/spec-$label-$v-r$r.txt
    done
  done
done
