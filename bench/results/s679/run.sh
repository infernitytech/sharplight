#!/bin/bash
# run.sh <round>: CUDA, the fused-combine `decode` (arm "default") against the hand-written decode kernel (arm "native":
# SHARPLIGHT_ATTN_DECODE_FUSED_WIDTH=0) on narrow-group models: verification steps (VerifyStep drafts 0,3,7) and plain steps of one
# sequence (VerifyStep ... plain 1, rows 1-16). Arms alternate per round. After #679 the default is the native kernel; ARMS="default fused"
# then compares it with SHARPLIGHT_ATTN_DECODE_FUSED_NATIVE=1 (the fused combine kept on PTX).
cd "$(dirname "$0")/../../.." || exit 1
G=~/models/gguf
round=$1
MODELS=${MODELS:-"$G/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf $G/Llama-3.2-1B-Instruct/Llama-3.2-1B-Instruct-Q8_0.gguf"}
OUT=${OUT:-bench/results/s679}
DEPTHS=${DEPTHS:-256,1024,4096}
arms=${ARMS:-"default native"}; [ $((round % 2)) = 0 ] && arms=$(echo $arms | awk '{print $2, $1}')
toggle() { case $1 in native) echo --toggle SHARPLIGHT_ATTN_DECODE_FUSED_WIDTH=0;; fused) echo --toggle SHARPLIGHT_ATTN_DECODE_FUSED_NATIVE=1;; esac; }
for m in $MODELS; do for a in $arms; do
  n=$(basename "$m" .gguf)
  dotnet bench/VerifyStep/bin/Release/net11.0/VerifyStep.dll "$m" cuda 0,3,7 "$DEPTHS" $(toggle $a) 2>>/tmp/s679.err | sed "s/^/$n arm $a /" >> "$OUT/round$round.txt"
  dotnet bench/VerifyStep/bin/Release/net11.0/VerifyStep.dll "$m" cuda 1,4,8,16 "$DEPTHS" plain 1 $(toggle $a) 2>>/tmp/s679.err | sed "s/^/$n arm $a /" >> "$OUT/round$round.txt"
done; done
