#!/bin/zsh
# usage: [ARMS="fused separate"] ab.sh <rounds> <outdir> <depth> [sizes] — rotated A/B of decode-attention configurations; per-launch minima of attention (decode + combine) summed over the layers
R=$1; O=$2; D=$3; S=${4:-8,9,16,32,64}; mkdir -p $O
B=${BATCHBENCH:-bench/BatchBench/bin/Release/net11.0/BatchBench.dll}
M=${MODEL:-~/models/gguf/Qwen3-0.6B/Qwen3-0.6B-Q4_K_M.gguf}
typeset -A E
E[base]="SHARPLIGHT_ATTN_DECODE_CFG=1024,128,64"
E[r4]="SHARPLIGHT_ATTN_DECODE_CFG=1024,128,64,4"
E[r2]="SHARPLIGHT_ATTN_DECODE_CFG=1024,128,64,2"
E[min256]="SHARPLIGHT_ATTN_DECODE_CFG=1024,256,64"
# #934: the fused combine on Metal (coherent device memory, default on macOS 15+) vs the separate decode_combine launch
E[fused]="SHARPLIGHT_ATTN_DECODE_CFG=1024,128,64"
E[separate]="SHARPLIGHT_DISABLE_FEATURES=coherent_device_memory"
names=(${=ARMS:-base r4 r2 min256})
k=${#names}
for r in $(seq 1 $R); do
  for i in $(seq 0 $((k - 1))); do
    n=${names[$(( (i + r) % k + 1 ))]}
    env ${=E[$n]} dotnet $B $M --provider metal --slots ${SLOTS:-64} --ctx $((D + 512)) --depth $D --sizes $S --reps 20 --modes greedy --profile $S --profile-mode greedy --profile-top 5000 > $O/raw-$n-$r.txt 2>&1
    awk -v n=$n -v r=$r '/^--- profile batch/{b=$4} / us  attention .*attn/{s[b]+=$6} END{for (x in s) printf "%s %d %d %.1f\n", n, r, x, s[x]}' $O/raw-$n-$r.txt >> $O/sums.txt
    # wall ms of the steps (min / median of the greedy column) per batch size
    awk -F'|' -v n=$n -v r=$r '/^\| [0-9]+ \|/{split($5, w, "[ /,]+"); printf "%s %d %d %s %s\n", n, r, $2 + 0, w[2], w[3]}' $O/raw-$n-$r.txt >> $O/wall.txt
  done
done
