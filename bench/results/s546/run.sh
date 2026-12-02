#!/bin/bash
# run.sh <round>: plain prompt steps (bench/VerifyStep ... plain), per provider and model, arms in alternating order (ARMS, default "0 65":
# flash attention from 8 rows per run against the decode kernel up to 64 rows; "0 default": the rule before #546 against FlashRowsFor).
cd "$(dirname "$0")/../../.." || exit 1
G=~/models/gguf
round=$1
MODELS=${MODELS:-"$G/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf $G/Llama-3.2-1B-Instruct/Llama-3.2-1B-Instruct-Q8_0.gguf $G/Qwen3-8B/Qwen3-8B-Q4_K_M.gguf"}
OUT=${OUT:-bench/results/s546}
ROWS=${ROWS:-8,12,16,24,32,48,64}
DEPTHS=${DEPTHS:-256,1024,4096,16384}
RUNS=${RUNS:-1}
arms=${ARMS:-"0 65"}; [ $((round % 2)) = 0 ] && arms=$(echo $arms | awk '{print $2, $1}')
for m in $MODELS; do for p in ${PROVIDERS:-vulkan cuda}; do for a in $arms; do for r in $RUNS; do
  n=$(basename "$m" .gguf)
  dotnet bench/VerifyStep/bin/Release/net11.0/VerifyStep.dll "$m" $p "$ROWS" "$DEPTHS" plain "$r" $([ $a = default ] || echo --toggle SHARPLIGHT_ATTN_FLASH_ROWS=$a) 2>>/tmp/s546.err |
    sed "s/^/$n $p arm $a /" >> "$OUT/round$round.txt"
done; done; done; done
