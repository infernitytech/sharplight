#!/bin/bash
# #2421: alternated step A/B of gemm_fp8_native.cu's E4M3 row store (signal-and-leave hand-over), Gemma 4 E4B FP8, BatchBench greedy /
# sampled, 30 steps, 1,792 tokens deep. A = SHARPLIGHT_FP8_DECODE_QSTORE=2 (the native decode forms store), B = default (they don't).
# usage (repository root): M=<gemma-4-E4B-it-FP8-dynamic> BB=<BatchBench of sharplight-server, -p:SharplightSource=local> \
#   [ROWSET="24 32 40 48 64"] bench/results/s2421/ab.sh   ->  bench/results/s2421/ab/
O=bench/results/s2421/ab; mkdir -p $O
one() { R=$1; tag=$2; shift 2; D=1792; env "$@" $BB "$M" --provider cuda --slots $R --ctx $((D + 256)) --depth $D --sizes $R --modes greedy,sampled --reps 30 --text > $O/${tag}_r${R}.txt 2>&1; }
for round in 1 2 3; do
  for R in ${ROWSET:-24 32 40 48 64}; do
    one $R A$round SHARPLIGHT_FP8_DECODE_QSTORE=2
    one $R B$round X=1
  done
done
grep -H "^| [0-9]" $O/*.txt
