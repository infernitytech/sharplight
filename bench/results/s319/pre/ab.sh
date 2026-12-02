#!/bin/zsh
# usage: pre/ab.sh <model> <rounds> <outdir> [sizes]  (#904, benchmarks §319, before the change: default (Q4_0 3 rows on the multi-column f32 matvec),
# few-row MMA kernel from 3 rows (mma3), the f32 matvec (matvec), row-invariant buckets (r4: the f32 split-K single-row kernel with 4 columns))
M=$1; R=$2; O=$3; S=${4:-1,3,4}; mkdir -p $O
B=${BATCHBENCH:-bench/BatchBench/bin/Release/net11.0/BatchBench.dll}   # run from the repository root
typeset -A E
E[default]=""
E[mma3]="SHARPLIGHT_MV_MMA_MIN_ROWS=3"
E[matvec]="SHARPLIGHT_MV_MMA=0"
E[r4]="SHARPLIGHT_ROW_INVARIANT=4"
names=(default mma3 matvec r4)
for r in $(seq 1 $R); do
  for i in 0 1 2 3; do
    n=${names[$(( (i + r) % 4 + 1 ))]}
    echo "== round $r $n" >> $O/$n.txt
    env ${=E[$n]} dotnet $B $M --provider metal --slots 8 --ctx 1024 --depth 256 --sizes $S --reps 30 --modes greedy --feedback 2>&1 | grep '^| [0-9]' >> $O/$n.txt
  done
done
