#!/bin/bash
# #2904: warp-specialized int4 MoE decode GEMM (SHARPLIGHT_Q4Z_MOE_DECODE_WS=1) vs the default form, BatchBench (sharplight-server,
# -p:SharplightSource=local) decode profiles as bench/results/s2903/ab.sh (rows given, 256 deep, --text greedy, token dumps), interleaved pairs.
# usage: BB=<BatchBench> ab.sh <checkpoint> [pairs] [rows...]
M=$1; P=${2:-2}; shift 2; O=${OUT:-bench/results/s2904/$(hostname -s)}; mkdir -p $O
for i in $(seq $P); do for v in ws base; do
  t=(); [ $v = ws ] && t=(--toggle SHARPLIGHT_Q4Z_MOE_DECODE_WS=1)
  for r in ${*:-64}; do
    $BB "$M" --provider cuda --slots 64 --ctx 512 --depth 256 --sizes $r --modes greedy --reps 20 --text --profile $r --profile-mode greedy \
      --profile-top 60 --dump-tokens $O/tokens${r}_${v}$i.jsonl "${t[@]}" > $O/decode${r}_${v}$i.txt 2>&1
  done
done; done
