#!/bin/bash
# #1275: the routing tile at 32 items per expert (8 x 64 = 512 prompt rows), interleaved runs: rule (128), forced 32, forced 128; also 8 x 48 (24 items)
M=~/models/hfsnap/Qwen3-30B-A3B-NVFP4; S=/tmp/sharplight/s1275/t512; mkdir -p $S; BB=bench/BatchBench/bin/Release/net11.0/BatchBench
one() { # tag spec env...
  env "${@:3}" $BB $M --provider cuda --slots 8 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed $2 --profile 0 --profile-top 30 > $S/$1.txt 2>&1
  echo "$1: GPU min $(grep -E '^\| *0 \|' $S/$1.txt | cut -d'|' -f6 | cut -d, -f2 | cut -d';' -f1) ms, profile $(grep 'GPU time' $S/$1.txt | awk '{print $3/10}') ms per step"; }
for i in 1 2 3; do for spec in 0+64x8 0+48x8; do
  one rule_${spec}_$i $spec X=1; one t32_${spec}_$i $spec SHARPLIGHT_NATIVE_FP4_MOE_TILE=32; one t128_${spec}_$i $spec SHARPLIGHT_NATIVE_FP4_MOE_TILE=128
done; done
