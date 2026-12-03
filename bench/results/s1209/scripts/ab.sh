#!/bin/bash
# ab.sh <tag> <rounds> (#1209, benchmarks.md section 358): 2,048-row prompt step + decode steps, alternating main (a worktree of
# origin/main at $S/main-wt with its BatchBench built) / this branch / the wide-norm FP4 rows on / both fusions off. From the repository root.
S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/1209; M=~/models/hfsnap/Qwen3-8B-FP4
BR=$PWD/bench/BatchBench/bin/Release/net11.0/BatchBench
BM=$S/main-wt/bench/BatchBench/bin/Release/net11.0/BatchBench
for r in $(seq 1 $2); do
  for v in main branch wide off; do
    B=$BR; E="X=1"
    [ $v = main ] && B=$BM
    [ $v = wide ] && E="SHARPLIGHT_NORM_FP4_WIDE_MIN_ROWS=17"
    [ $v = off ] && E="SHARPLIGHT_NORM_FP4_COPY=0 SHARPLIGHT_FP4_QSTORE_MIN_ROWS=0"
    if [ $v != wide ]; then env $E $B $M --provider cuda --slots 64 --ctx 512 --batch 2048 --modes greedy --reps 20 --text --mixed 0+256x8 > $S/$1_prompt_${v}_$r.txt 2>&1; fi
    env $E $B $M --provider cuda --slots 128 --ctx 512 --depth 256 --sizes 16,32,64,128 --modes greedy --reps 30 --text > $S/$1_decode_${v}_$r.txt 2>&1
  done
done
