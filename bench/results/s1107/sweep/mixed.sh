#!/bin/bash
# usage: mixed.sh <tag> <batch> <mixed spec> — prompt step GPU ms and expert GEMM kernels
BB=bench/BatchBench/bin/Release/net11.0/BatchBench
$BB ~/models/hfsnap/Qwen3-30B-A3B-NVFP4 --provider cuda --slots 64 --ctx 512 --batch $2 --modes greedy --reps 10 --text --mixed $3 \
  --profile 0 --profile-top 60 > /tmp/sharplight/s1107/m_$1.txt 2>&1
grep -E "^\| *0 \|" /tmp/sharplight/s1107/m_$1.txt | cut -c1-90; grep -E "matmul-id.*gemm_fp4" /tmp/sharplight/s1107/m_$1.txt | awk '{print $6, $7, $8, $9}'
