#!/bin/bash
# #1275: 2,048-row prompt step, current build (cur) against the #1160 merge build (old, 88a807a26 in /tmp/sharplight/wt1160), interleaved.
M=~/models/hfsnap/Qwen3-30B-A3B-NVFP4; S=/tmp/sharplight/s1275/ab; mkdir -p $S
one() { # tag BatchBench-dir
  $2/BatchBench $M --provider cuda --slots 8 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed 0+256x8 --profile 0 --profile-top 30 > $S/$1.txt 2>&1
  echo "$1: GPU min $(grep -E '^\| *0 \|' $S/$1.txt | cut -d'|' -f6 | cut -d, -f2 | cut -d';' -f1) ms, profile $(grep 'GPU time' $S/$1.txt | awk '{print $3/10}') ms per step"; }
for i in 1 2 3 4; do one cur$i bench/BatchBench/bin/Release/net11.0; one old$i /tmp/sharplight/wt1160/bench/BatchBench/bin/Release/net11.0; done
