#!/bin/zsh
# usage: ab.sh <model> <rounds> <outdir> [sizes] [armB-env]  (#908: rotated A/B of a matvec_mma refinement against its toggle-off arm)
# Arm "new" runs the default build, arm "old" the toggle in $5 (default SHARPLIGHT_MULTI_MV_MMA=0, the switch of multi-mma.patch;
# the wide-load arm was SHARPLIGHT_MV_MACROS=MM_LOAD16=0). Run from the repository root (benchmarks §344).
M=$1; R=$2; O=$3; S=${4:-3,4,5,8}; mkdir -p $O
B=${BATCHBENCH:-bench/BatchBench/bin/Release/net11.0/BatchBench.dll}
typeset -A E
E[new]=""
E[old]=${5:-SHARPLIGHT_MULTI_MV_MMA=0}
names=(new old)
for r in $(seq 1 $R); do
  for i in 0 1; do
    n=${names[$(( (i + r) % 2 + 1 ))]}
    echo "== round $r $n" >> $O/$n.txt
    env ${=E[$n]} dotnet $B $M --provider metal --slots 8 --ctx 1024 --depth 256 --sizes $S --reps 30 --modes greedy --feedback 2>&1 | grep '^| [0-9]' >> $O/$n.txt
  done
done
