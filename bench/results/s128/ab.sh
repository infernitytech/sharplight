#!/bin/bash
# Alternated full-step A/B: base, SPLITK_FUSED=1, PROBE95=1 (alpha reuses beta's matmul: upper bound of a fold), both.
# usage: ab.sh <model> <tag> <rounds> <out>
M=$1; TAG=$2; R=$3; OUT=$4
BB=bench/BatchBench/bin/Release/net11.0/BatchBench
for r in $(seq 1 $R); do
  for p in vulkan cuda; do
    for v in base fused probe probefused; do
      e=(); case $v in fused) e=(SHARPLIGHT_SPLITK_FUSED=1);; probe) e=(PROBE95=1);; probefused) e=(PROBE95=1 SHARPLIGHT_SPLITK_FUSED=1);; esac
      echo "=== $TAG round $r $p $v" >> $OUT
      env "${e[@]}" $BB $M --provider $p --slots 16 --ctx 2048 --modes greedy --sizes 8,16 --reps 40 2>&1 | grep -E '^\| (8|16) ' >> $OUT
    done
  done
done
