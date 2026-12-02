#!/bin/zsh
# usage: ab.sh <model> <rounds> <outdir> [sizes] [extra env for the wide arm]  (#907, benchmarks §320: rotated A/B of matvec_mma's two-tile
# form at 9-16 rows against the GEMM path, SHARPLIGHT_MV_MMA_MAX_ROWS=8)
M=$1; R=$2; O=$3; S=${4:-8,9,12,16}; X=${5:-}; mkdir -p $O
B=${BATCHBENCH:-bench/BatchBench/bin/Release/net11.0/BatchBench.dll}   # run from the repository root
typeset -A E
E[wide]="$X"
E[gemm]="SHARPLIGHT_MV_MMA_MAX_ROWS=8"
names=(wide gemm)
for r in $(seq 1 $R); do
  for i in 0 1; do
    n=${names[$(( (i + r) % 2 + 1 ))]}
    echo "== round $r $n" >> $O/$n.txt
    env ${=E[$n]} dotnet $B $M --provider metal --slots 16 --ctx 1024 --depth 256 --sizes $S --reps 30 --modes greedy --feedback 2>&1 | grep '^| [0-9]' >> $O/$n.txt
  done
done
