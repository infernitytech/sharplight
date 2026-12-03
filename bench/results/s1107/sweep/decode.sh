#!/bin/bash
# usage: decode.sh <tag> <rows> — decode step at <rows> sequences, expert GEMM kernels
BB=bench/BatchBench/bin/Release/net11.0/BatchBench
$BB ~/models/hfsnap/Qwen3-30B-A3B-NVFP4 --provider cuda --slots 64 --ctx 512 --depth 256 --sizes $2 --modes greedy --reps 20 --text \
  --profile $2 --profile-mode greedy --profile-top 60 > /tmp/sharplight/s1107/d_$1.txt 2>&1
grep -E "^\| *$2 \|" /tmp/sharplight/s1107/d_$1.txt; grep -E "matmul-id.*gemm_fp4" /tmp/sharplight/s1107/d_$1.txt | awk '{print $6, $7, $8, $9}'
