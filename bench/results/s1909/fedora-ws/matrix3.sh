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
MX="16+0,16+80,16+80@896,16+240,8+80,4+80"
run fin-q25-7b ~/models/gguf/Qwen2.5-7B-Instruct/Qwen2.5-7B-Instruct-Q4_K_M.gguf 1000 2048 "$MX"
run fin-q3-8b ~/models/gguf/Qwen3-8B/Qwen3-8B-Q8_0.gguf 1000 2048 "$MX"
SLOTS=17 run fin-q25-7b-d4k ~/models/gguf/Qwen2.5-7B-Instruct/Qwen2.5-7B-Instruct-Q4_K_M.gguf 4000 4400 "16+80,8+80,4+80"
