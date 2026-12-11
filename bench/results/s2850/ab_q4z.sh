#!/bin/bash
# #2850: W4A16 MoE decode A/B (x through L1 vs L2 only), BatchBench decode profiles as bench/results/s1021/profile.sh (64 / 16 rows,
# 256 deep, --text greedy), interleaved on / off pairs. usage: BB=<BatchBench> ab_q4z.sh <checkpoint> [pairs] [rows...]
M=$1; P=${2:-2}; shift 2; O=${OUT:-bench/results/s2850/$(hostname -s)/prof}; mkdir -p $O
for r in ${*:-64}; do for i in $(seq $P); do for v in on off; do
  t=(); [ $v = off ] && t=(--toggle SHARPLIGHT_Q4Z_MOE_DECODE_X_L1=0)
  $BB "$M" --provider cuda --slots 64 --ctx 512 --depth 256 --sizes $r --modes greedy --reps 20 --text --profile $r --profile-mode greedy \
    --profile-top 60 "${t[@]}" > $O/sl_qwen4-w4a16_decode${r}_${v}$i.txt 2>&1
done; done; done
