#!/bin/bash
# Alternated full-step A/B on the 27B Q8_0 (BatchBench, 16 slots, greedy, 40 reps). Variants: capN = SHARPLIGHT_MMVQ_MAX_ROWS=N
# (cap8: the int-dot matvec up to 8 rows, the old default; cap4: rows 5-8 on the direct skinny GEMM; cap1: rows 2-8 there),
# default = no switch (the build's rule).
# usage: [VARIANTS="cap8 default"] [CTX=1024] ab.sh <model> <tag> <rounds> <out> [sizes]
M=$1; TAG=$2; R=$3; OUT=$4; S=${5:-2,3,4,5,6,7,8}
BB=bench/BatchBench/bin/Release/net11.0/BatchBench
for r in $(seq 1 $R); do
  for p in vulkan cuda; do
    for v in ${VARIANTS:-cap8 cap4 cap1}; do
      e=(); [ "$v" != default ] && e=(SHARPLIGHT_MMVQ_MAX_ROWS=${v#cap})
      echo "=== $TAG round $r $p $v" >> $OUT
      env "${e[@]}" $BB $M --provider $p --slots 16 --ctx ${CTX:-2048} --modes greedy --sizes $S --reps 40 2>&1 | grep -E '^\| [0-9]+ ' >> $OUT
    done
  done
done
