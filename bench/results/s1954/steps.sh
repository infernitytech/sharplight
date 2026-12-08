#!/bin/bash
# #1954: Qwen3-30B-A3B-NVFP4 prompt steps (8 sequences of R prompt rows) with #1953's down projection ("before": the quad transpose of the
# bf16 store, router weights once per weight tile: SHARPLIGHT_NATIVE_FP4_MOE_LANE_COLUMNS=0 SHARPLIGHT_NATIVE_FP4_MOE_ROW_OPERANDS=0),
# lane columns 1 ("yt1", row operands on) and the new default ("yt2": lane columns 2, row operands on), interleaved, ROUNDS rounds; raw
# BatchBench outputs to $SHARPLIGHT_SCRATCH/s1954/steps (not kept). BatchBench is sharplight-server's, built against this checkout
# (dotnet build ../sharplight-server/bench/BatchBench -c Release -p:SharplightSource=local).
# usage (repo root): bench/results/s1954/steps.sh > bench/results/s1954/steps.log
M=~/models/hfsnap/Qwen3-30B-A3B-NVFP4; BB=${BB:-../sharplight-server/bench/BatchBench/bin/Release/net11.0/BatchBench}
O=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1954/steps; mkdir -p $O
uptime; nvidia-smi --query-gpu=name,clocks.sm,power.limit --format=csv,noheader
mix() { # tag spec env...
  env "${@:3}" $BB $M --provider cuda --slots 8 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed $2 --profile 0 --profile-top 30 > $O/m_$1.txt 2>&1
  echo "== $1 $2 ${*:3}"; grep -E "^\| *0 \|" $O/m_$1.txt | cut -c1-90
  grep -E "GPU time|matmul-id.*fp4|Add\]\+RmsNorm" $O/m_$1.txt | awk '{print $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12}'; }
for i in $(seq 1 ${ROUNDS:-3}); do
  for spec in ${SPECS:-0+64x8 0+128x8 0+256x8}; do
    mix before_${spec}_$i $spec SHARPLIGHT_NATIVE_FP4_MOE_LANE_COLUMNS=0 SHARPLIGHT_NATIVE_FP4_MOE_ROW_OPERANDS=0
    mix yt1_${spec}_$i $spec SHARPLIGHT_NATIVE_FP4_MOE_LANE_COLUMNS=1
    mix yt2_${spec}_$i $spec X=1
  done
done
echo STEPSDONE
