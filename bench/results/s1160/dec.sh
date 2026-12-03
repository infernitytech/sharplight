#!/bin/bash
# usage: dec.sh <tag> <rows>  (env passes through)
BB=bench/BatchBench/bin/Release/net11.0/BatchBench
$BB ~/models/hfsnap/Qwen3-30B-A3B-NVFP4 --provider cuda --slots 64 --ctx 512 --depth 256 --sizes $2 --modes greedy --reps 20 --text \
  --profile $2 --profile-mode greedy --profile-top 60 > /tmp/sharplight/s1160/d_$1.txt 2>&1
grep -E "^\| *$2 \|" /tmp/sharplight/s1160/d_$1.txt; grep -E "GPU time|matmul-id.*(gemm_fp4|quantize)" /tmp/sharplight/s1160/d_$1.txt | awk '{print $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11}'
