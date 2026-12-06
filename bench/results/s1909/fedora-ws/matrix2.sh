#!/bin/bash
cd "$(git rev-parse --show-toplevel)"
eval "$(~/.dotnetup/dotnetup env script --shell bash --dotnet --dotnetup)"
export SHARPLIGHT_SCRATCH=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}
O=${OUT:-$SHARPLIGHT_SCRATCH/1909}
run() { # tag model depth ctx mixed extra...
  tag=$1; m=$2; d=$3; c=$4; mx=$5; shift 5
  for pass in 1 2; do for v in 1 0; do
    dotnet bench/BatchBench/bin/Release/net11.0/BatchBench.dll $m --provider cuda --slots ${SLOTS:-20} --ctx $c --depth $d --reps 20 --modes greedy --mixed $mx --toggle SHARPLIGHT_ATTN_MIXED_SPLIT=$v "$@" > $O/$tag.split$v.p$pass.txt 2>&1
  done; done
}
MX="16+0,16+80,16+80@896,16+240,8+0,8+80,4+0,4+80"
MX="16+0,16+80,16+80@896,16+240,8+0,8+80,4+0,4+80"
SLOTS=17 run q38-27b ~/models/gguf/Qwen3.8-27B/Qwen3.8-27B-UD-Q4_K_M.gguf 1000 2048 "$MX" --batch 256
run q3-06b ~/models/gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf 1000 2048 "$MX"
run l32-1b ~/models/gguf/Llama-3.2-1B/Llama-3.2-1B-Instruct-Q8_0.gguf 1000 2048 "$MX"
echo done > $O/MATRIX2_DONE
