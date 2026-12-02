#!/bin/zsh
# usage: ab.sh <model> <rounds> <outdir>  (#816, benchmarks §312: rotated A/B of plain / row-invariant compiles, int-dot vs f32 single rows)
M=$1; R=$2; O=$3; mkdir -p $O
B=${BATCHBENCH:-bench/BatchBench/bin/Release/net11.0/BatchBench.dll}   # run from the repository root
typeset -A E
E[plain]=""
E[f32]="SHARPLIGHT_MMVQ_MAX_ROWS=0"
E[r4]="SHARPLIGHT_ROW_INVARIANT=4"
E[r4f32]="SHARPLIGHT_ROW_INVARIANT=4 SHARPLIGHT_MMVQ_MAX_ROWS=0"
E[r8]="SHARPLIGHT_ROW_INVARIANT=8"
E[r8f32]="SHARPLIGHT_ROW_INVARIANT=8 SHARPLIGHT_MMVQ_MAX_ROWS=0"
names=(plain f32 r4 r4f32 r8 r8f32)
for r in $(seq 1 $R); do
  for i in $(seq 0 5); do
    n=${names[$(( (i + r) % 6 + 1 ))]}
    echo "== round $r $n" >> $O/$n.txt
    env ${=E[$n]} dotnet $B $M --provider metal --slots 8 --sizes 1,2,4,8 --reps 40 --modes greedy 2>&1 | grep '^| [0-9]' >> $O/$n.txt
  done
done
