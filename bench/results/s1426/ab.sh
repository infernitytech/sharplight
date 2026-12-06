#!/bin/bash
# #1426: Qwen3-30B-A3B-NVFP4 2,048-row prompt steps (BatchBench --mixed 0+256x8, 8 slots), settings interleaved over rounds; prints the
# step's free-running GPU ms and the profiled down projection (matmul-id [128x768→2048] ... fp4) per run. Raw outputs in $S/ab/.
# usage (repo root): bench/results/s1426/ab.sh <rounds> "<tag>:<VAR=VALUE,...>" ...   (an empty settings list: the defaults)
M=~/models/hfsnap/Qwen3-30B-A3B-NVFP4; BB=bench/BatchBench/bin/Release/net11.0/BatchBench
S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1426/ab; mkdir -p $S
rounds=$1; shift
nvidia-smi --query-gpu=name,clocks.sm,power.limit --format=csv,noheader
for r in $(seq 1 $rounds); do
  for cfg in "$@"; do
    tag=${cfg%%:*}; envs=${cfg#*:}; envs=${envs//,/ }
    env $envs $BB $M --provider cuda --slots 8 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed ${SPEC:-0+256x8} --profile 0 --profile-top 30 > $S/${tag}_$r.txt 2>&1
    step=$(grep -E "^\| *0 \|" $S/${tag}_$r.txt | cut -d'|' -f6 | awk '{print $1}')
    down=$(grep -E "matmul-id \[128x768→2048\].*\+epilogue fp4" $S/${tag}_$r.txt | head -1 | awk '{print $1, $6, $7}')
    gu=$(grep -E "matmul-id \[128x2048→768\].*gemm_fp4_native" $S/${tag}_$r.txt | head -1 | awk '{print $1}')
    norm=$(grep -E "fused\[Add\]\+RmsNorm" $S/${tag}_$r.txt | head -1 | awk '{print $1}')
    echo "$tag r$r step $step | down $down | gate/up $gu | add+norm $norm"
  done
done
