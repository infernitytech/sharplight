#!/bin/bash
# batch.sh <round>: batched decode (BatchBench --slots 64, 1-64 sequences, greedy) on CUDA, arms as in run.sh.
cd "$(dirname "$0")/../../.." || exit 1
G=~/models/gguf
round=$1
MODELS=${MODELS:-"$G/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf $G/Llama-3.2-1B-Instruct/Llama-3.2-1B-Instruct-Q8_0.gguf"}
OUT=${OUT:-bench/results/s679}
arms=${ARMS:-"default native"}; [ $((round % 2)) = 0 ] && arms=$(echo $arms | awk '{print $2, $1}')
toggle() { case $1 in native) echo --toggle SHARPLIGHT_ATTN_DECODE_FUSED_WIDTH=0;; fused) echo --toggle SHARPLIGHT_ATTN_DECODE_FUSED_NATIVE=1;; esac; }
for m in $MODELS; do for d in ${DEPTHS:-1024 4096}; do for a in $arms; do
  n=$(basename "$m" .gguf)
  dotnet bench/BatchBench/bin/Release/net11.0/BatchBench.dll "$m" --provider cuda --slots 64 --ctx $((d + 512)) --depth $d --sizes 1,4,16,64 --modes greedy --reps 40 $(toggle $a) 2>>/tmp/s679b.err |
    sed "s/^/$n depth $d arm $a /" >> "$OUT/batch$round.txt"
done; done; done
