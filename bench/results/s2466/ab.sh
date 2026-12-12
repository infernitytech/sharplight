#!/bin/bash
# #2466 (after #2421's ab.sh): alternated step A/B of gemm_fp8_native.cu's E4M3 row store on the RTX PRO 6000, BatchBench greedy / sampled,
# 30 steps, 1,792 tokens deep. A = SHARPLIGHT_FP8_DECODE_QSTORE=2 (the native decode forms store), B = default (they don't).
# usage (repository root): M=<FP8 checkpoint> BB=<BatchBench of sharplight-server, -p:SharplightSource=local> TAG=<model tag> \
#   [ROWSET="24 32 40 48 64"] bench/results/s2466/ab.sh   ->  bench/results/s2466/ab/
O=bench/results/s2466/ab; mkdir -p $O
one() { R=$1; tag=$2; shift 2; D=1792; env "$@" $BB "$M" --provider cuda --slots $R --ctx $((D + 256)) --depth $D --sizes $R --modes greedy,sampled --reps 30 --text > $O/${TAG}_${tag}_r${R}.txt 2>&1; }
for round in 1 2 3; do
  for R in ${ROWSET:-24 32 40 48 64}; do
    one $R A$round SHARPLIGHT_FP8_DECODE_QSTORE=2
    one $R B$round X=1
  done
done
grep -H "^| [0-9]" $O/${TAG}_*.txt
