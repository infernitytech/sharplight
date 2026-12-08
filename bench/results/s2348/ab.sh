#!/bin/bash
# #2348: per-kernel profiles and an alternated step A/B of the FP8 decode GEMMs' E4M3 row store, Gemma 4 E4B FP8, BatchBench greedy /
# sampled, 30 steps. 16 rows x 4,096 tokens: A = default (gemm_fp8_decode.cu stores), B = SHARPLIGHT_FP8_DECODE_QSTORE=0;
# 64 rows x 1,792: A = SHARPLIGHT_FP8_DECODE_QSTORE=2 (gemm_fp8_native.cu's tail split stores), B = default (no store at 64 rows).
# usage (repository root): M=<gemma-4-E4B-it-FP8-dynamic> BB=<BatchBench> bench/results/s2348/ab.sh   ->  bench/results/s2348/{prof,ab}/
P=bench/results/s2348/prof; O=bench/results/s2348/ab; mkdir -p $P $O
OUT=$P ROWS=16 DEPTH=4096 ONLY=sl BB=$BB bench/results/s1943/profile.sh e4b-fp8-A "$M"
OUT=$P ROWS=16 DEPTH=4096 ONLY=sl BB="env SHARPLIGHT_FP8_DECODE_QSTORE=0 $BB" bench/results/s1943/profile.sh e4b-fp8-B "$M"
OUT=$P ROWS=64 DEPTH=1792 ONLY=sl BB="env SHARPLIGHT_FP8_DECODE_QSTORE=2 $BB" bench/results/s1943/profile.sh e4b-fp8-A "$M"
OUT=$P ROWS=64 DEPTH=1792 ONLY=sl BB=$BB bench/results/s1943/profile.sh e4b-fp8-B "$M"
one() { R=$1; D=$2; tag=$3; shift 3; env "$@" $BB "$M" --provider cuda --slots $R --ctx $((D + 256)) --depth $D --sizes $R --modes greedy,sampled --reps 30 --text > $O/${tag}_r${R}.txt 2>&1; }
for round in 1 2 3; do
  one 16 4096 A$round X=1
  one 16 4096 B$round SHARPLIGHT_FP8_DECODE_QSTORE=0
  one 64 1792 A$round SHARPLIGHT_FP8_DECODE_QSTORE=2
  one 64 1792 B$round X=1
done
grep -H "^| [0-9]" $O/*.txt
