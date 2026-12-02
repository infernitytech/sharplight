#!/bin/zsh
# usage: ab.sh <rounds> <outdir> <depth> [sizes] — rotated A/B of decode-attention configurations; per-launch minima of attention (decode + combine) summed over the layers
R=$1; O=$2; D=$3; S=${4:-8,9,16,32,64}; mkdir -p $O
B=${BATCHBENCH:-bench/BatchBench/bin/Release/net11.0/BatchBench.dll}
M=${MODEL:-~/models/gguf/Qwen3-0.6B/Qwen3-0.6B-Q4_K_M.gguf}
typeset -A E
E[base]="SHARPLIGHT_ATTN_DECODE_CFG=1024,128,64"
E[r4]="SHARPLIGHT_ATTN_DECODE_CFG=1024,128,64,4"
E[r2]="SHARPLIGHT_ATTN_DECODE_CFG=1024,128,64,2"
E[min256]="SHARPLIGHT_ATTN_DECODE_CFG=1024,256,64"
names=(${=ARMS:-base r4 r2 min256})
k=${#names}
for r in $(seq 1 $R); do
  for i in $(seq 0 $((k - 1))); do
    n=${names[$(( (i + r) % k + 1 ))]}
    env ${=E[$n]} dotnet $B $M --provider metal --slots ${SLOTS:-64} --ctx $((D + 512)) --depth $D --sizes $S --reps 20 --modes greedy --profile $S --profile-mode greedy --profile-top 5000 > $O/raw-$n-$r.txt 2>&1
    awk -v n=$n -v r=$r '/^--- profile batch/{b=$4} / us  attention .*attn/{s[b]+=$6} END{for (x in s) printf "%s %d %d %.1f\n", n, r, x, s[x]}' $O/raw-$n-$r.txt >> $O/sums.txt
  done
done
