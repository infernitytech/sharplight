#!/bin/bash
# usage: prompt.sh <tag>  — 2,048-row prompt step profile of Qwen3-30B-A3B-NVFP4
BB=bench/BatchBench/bin/Release/net11.0/BatchBench
$BB ~/models/hfsnap/Qwen3-30B-A3B-NVFP4 --provider cuda --slots 64 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed 0+256x8 \
  --profile 0 --profile-top 60 > /tmp/sharplight/s1107/p_$1.txt 2>&1
grep -E "^\| *0 \|" /tmp/sharplight/s1107/p_$1.txt; grep -E "matmul-id.*gemm_fp4" /tmp/sharplight/s1107/p_$1.txt
