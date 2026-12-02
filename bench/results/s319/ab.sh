#!/bin/zsh
# usage: ab.sh <model> <rounds> <outdir> [sizes]  (#904, benchmarks §319: rotated A/B of plain Metal steps — new rule (Q4_0 3-4 rows on the
# f32 split-K single-row kernel with 4 columns), old rule (SHARPLIGHT_METAL_MATVEC_ROWS=0), new rule with q / k / v as one launch at 3-4 rows,
# row-invariant buckets up to 4 rows)
M=$1; R=$2; O=$3; S=${4:-1,2,3,4,5,8}; mkdir -p $O
B=${BATCHBENCH:-bench/BatchBench/bin/Release/net11.0/BatchBench.dll}   # run from the repository root
typeset -A E
E[new]=""
E[old]="SHARPLIGHT_METAL_MATVEC_ROWS=0"
E[multi4]="SHARPLIGHT_MULTI_MATVEC_MAX_ROWS=4"
E[r4]="SHARPLIGHT_ROW_INVARIANT=4"
names=(new old multi4 r4)
for r in $(seq 1 $R); do
  for i in 0 1 2 3; do
    n=${names[$(( (i + r) % 4 + 1 ))]}
    echo "== round $r $n" >> $O/$n.txt
    env ${=E[$n]} dotnet $B $M --provider metal --slots 8 --ctx 1024 --depth 256 --sizes $S --reps 30 --modes greedy --feedback 2>&1 | grep '^| [0-9]' >> $O/$n.txt
  done
done
