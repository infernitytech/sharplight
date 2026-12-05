#!/bin/bash
cd "$(git rev-parse --show-toplevel)"
export DOTNET_ROOT=~/.dotnet
M=~/models/hfsnap/Qwen3-8B-FP4; B=bench/BatchBench/bin/Release/net11.0/BatchBench; O=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/1276/ab; mkdir -p $O
for r in 1 2 3; do
  for v in on off; do
    if [ $v = off ]; then E="SHARPLIGHT_ATTN_FP4_MIN_ROWS=0"; else E="SHARPLIGHT_ATTN_FP4_X=1"; fi
    env $E $B $M --provider cuda --slots 64 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed 0+256x8 --profile 0 --profile-top 12 > $O/p8_${v}_$r.txt 2>&1
    env $E $B $M --provider cuda --slots 1 --ctx 4096 --batch 2048 --modes greedy --reps 10 --text --mixed 0+2048x1 --profile 0 --profile-top 12 > $O/p1_${v}_$r.txt 2>&1
    env $E $B $M --provider cuda --slots 128 --ctx 1024 --batch 2048 --modes greedy --reps 30 --text --sizes 64,128 > $O/d_${v}_$r.txt 2>&1
  done
done
echo done > $O/finished
