#!/bin/bash
# #1636: prompt steps (8 x 256 = 2,048 rows: full tiles; 8 x 70 = 560 rows: partial 128-row tiles) of the predicated-store kernels
# against the branchy ones, as bench/results/s1274/dense.sh. Two BatchBench builds (before = origin/main's kernels, after = this
# branch), runs alternate before / after per model and spec; DUMP=<dir> also writes the after runs' kernels (SHARPLIGHT_DUMP_KERNELS).
# prompt.sh <before BatchBench dir> <after BatchBench dir> [rounds]
B=$1; A=$2; R=${3:-2}
OUT=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1636
mkdir -p $OUT
MODELS="$HOME/models/hfsnap/Qwen3-8B-FP4 $HOME/models/hfsnap/Qwen3-8B-FP8 $HOME/models/gguf/Qwen3-8B/Qwen3-8B-Q4_K_M.gguf $HOME/models/hfsnap/Qwen3.8-27B-AWQ-INT4 $HOME/models/gguf/Qwen3.8-35B-A3B-Distill/Qwen3.8-35B-A3B-Q4_K_M.gguf"
for m in $MODELS; do
  name=$(basename $m .gguf)
  for spec in 0+256x8 0+70x8; do
    for r in $(seq 1 $R); do
      for side in before after; do
        dir=$B; [ $side = after ] && dir=$A
        f=$OUT/${name}_${spec}_${side}_$r.txt
        if [ $side = after ] && [ -n "$DUMP" ]; then export SHARPLIGHT_DUMP_KERNELS=$DUMP; else unset SHARPLIGHT_DUMP_KERNELS; fi
        $dir/BatchBench $m --provider cuda --slots 8 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed $spec > $f 2>&1
        echo "$name $spec $side $r: $(grep -E '^\| *0 \|' $f | cut -c1-110)"
      done
    done
  done
done
