#!/bin/bash
# #2903: compact Q4Z_G32 expert stacks (Q4Z_G32C) on vs off (SHARPLIGHT_Q4Z_MOE_COMPACT=0), BatchBench (sharplight-server,
# -p:SharplightSource=local) on Qwen4-35B-A3B-AWQ-INT4: decode profiles as bench/results/s2850/ab_q4z.sh (rows given, 256 deep, --text greedy)
# and the 8 x 256-row prompt step of docs/benchmarks/2772.md, interleaved on / off pairs.
# usage: BB=<BatchBench> ab.sh <checkpoint> [pairs] [rows...]
M=$1; P=${2:-2}; shift 2; O=${OUT:-bench/results/s2903/$(hostname -s)}; mkdir -p $O
for i in $(seq $P); do for v in on off; do
  t=(); [ $v = off ] && t=(--toggle SHARPLIGHT_Q4Z_MOE_COMPACT=0)
  for r in ${*:-64}; do
    $BB "$M" --provider cuda --slots 64 --ctx 512 --depth 256 --sizes $r --modes greedy --reps 20 --text --profile $r --profile-mode greedy \
      --profile-top 60 --dump-tokens $O/tokens${r}_${v}$i.jsonl "${t[@]}" > $O/decode${r}_${v}$i.txt 2>&1
  done
  $BB "$M" --provider cuda --slots 64 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed 0+256x8 --profile 0 --profile-top 60 \
    "${t[@]}" > $O/prompt2048_${v}$i.txt 2>&1
done; done
