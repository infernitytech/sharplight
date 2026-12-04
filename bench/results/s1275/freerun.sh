#!/bin/bash
# #1275: the 2,048-row prompt step runs ~7.5 ms slower free-running (GPU min) than the sum of its serialized profile; §346 had both equal.
# A/B of launch features and paths, with the SM clock / power sampled (nvidia-smi every 200 ms) during each run.
# usage (repo root): bench/results/s1275/freerun.sh [BatchBench dir] > freerun.log
M=~/models/hfsnap/Qwen3-30B-A3B-NVFP4; S=/tmp/sharplight/s1275/fr; mkdir -p $S
BB=${1:-bench/BatchBench/bin/Release/net11.0}/BatchBench
run() { # tag env...
  nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits -lms 200 > $S/$1.smi & SP=$!
  env "${@:2}" $BB $M --provider cuda --slots 8 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed 0+256x8 --profile 0 --profile-top 30 > $S/$1.txt 2>&1
  kill $SP; wait $SP 2>/dev/null
  echo "$1: GPU min $(grep -E '^\| *0 \|' $S/$1.txt | cut -d'|' -f6 | cut -d, -f2 | cut -d';' -f1) ms, profile $(grep 'GPU time' $S/$1.txt | awk '{print $3/10}') ms per step," \
    "SM clock median $(awk -F, '$2>100{print $1}' $S/$1.smi | sort -n | awk '{a[NR]=$1}END{print a[int(NR/2)+1]}') MHz, power median $(awk -F, '$2>100{print $2}' $S/$1.smi | sort -n | awk '{a[NR]=$1}END{print a[int(NR/2)+1]}') W"; }
run ${TAG:-}base X=1
run nodep SHARPLIGHT_DISABLE_FEATURES=dependent_launches
run noconc SHARPLIGHT_CUDA_CONCURRENT=0
run notma SHARPLIGHT_NATIVE_FP4_MOE_TMA=0
run nonarrow SHARPLIGHT_NATIVE_F16_NARROW=0
run base2 X=1
