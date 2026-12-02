#!/bin/zsh
# usage: ab.sh <model> <rounds> <outdir> [sizes]  (#825, benchmarks §314: rotated A/B of the few-row MMA kernel against the f32 matvec)
M=$1; R=$2; O=$3; S=${4:-1,2,3,4,5,8}; mkdir -p $O
B=${BATCHBENCH:-bench/BatchBench/bin/Release/net11.0/BatchBench.dll}   # run from the repository root
typeset -A E
E[mma]=""
E[matvec]="SHARPLIGHT_MV_MMA=0"
names=(mma matvec)
for r in $(seq 1 $R); do
  for i in 0 1; do
    n=${names[$(( (i + r) % 2 + 1 ))]}
    echo "== round $r $n" >> $O/$n.txt
    env ${=E[$n]} dotnet $B $M --provider metal --slots 8 --ctx 1024 --depth 256 --sizes $S --reps 30 --modes greedy --feedback 2>&1 | grep '^| [0-9]' >> $O/$n.txt
  done
done
