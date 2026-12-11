#!/bin/bash
# #2903: the down stacks (K = 512) compact vs stored: SHARPLIGHT_Q4Z_MOE_COMPACT_MIN_K=256 (every stack compact) vs the default 1,024
# (down stored), interleaved pairs of ab.sh's 64-row decode profile and 8 x 256-row prompt step. usage: BB=<BatchBench> ab_down.sh <checkpoint> [pairs]
M=$1; P=${2:-3}; O=${OUT:-bench/results/s2903/$(hostname -s)/down}; mkdir -p $O
for i in $(seq $P); do for v in on off; do
  t=(); [ $v = on ] && t=(--toggle SHARPLIGHT_Q4Z_MOE_COMPACT_MIN_K=256)
  $BB "$M" --provider cuda --slots 64 --ctx 512 --depth 256 --sizes 64 --modes greedy --reps 20 --text --profile 64 --profile-mode greedy \
    --profile-top 60 "${t[@]}" > $O/decode64_${v}$i.txt 2>&1
  $BB "$M" --provider cuda --slots 64 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed 0+256x8 --profile 0 --profile-top 60 \
    "${t[@]}" > $O/prompt2048_${v}$i.txt 2>&1
done; done
