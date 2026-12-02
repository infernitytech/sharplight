#!/bin/zsh
# usage: ab.sh <model> <rounds> <outdir> [sizes] [extra env for the blk arm]  (#921: rotated A/B of matvec_mma's per-block f16 form
# (MM_BLK: by default Q4_0 / Q6_K at 9-16 rows; pass MM_BLK=1 as extra env for all four formats) against the f32 load8 form, SHARPLIGHT_MV_MACROS=MM_BLK=0; the M6 drifts, §297)
M=$1; R=$2; O=$3; S=${4:-3,4,8,9,12,16}; X=${5:-}; mkdir -p $O
B=${BATCHBENCH:-bench/BatchBench/bin/Release/net11.0/BatchBench.dll}   # run from the repository root
typeset -A E
E[blk]="$X"
E[f32]="SHARPLIGHT_MV_MACROS=MM_BLK=0"
names=(blk f32)
for r in $(seq 1 $R); do
  for i in 0 1; do
    n=${names[$(( (i + r) % 2 + 1 ))]}
    echo "== round $r $n" >> $O/$n.txt
    env ${=E[$n]} dotnet $B $M --provider metal --slots 16 --ctx 1024 --depth 256 --sizes $S --reps 30 --modes greedy --feedback 2>&1 | grep '^| [0-9]' >> $O/$n.txt
  done
done
