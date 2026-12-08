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
run q25-7b ~/models/gguf/Qwen2.5-7B-Instruct/Qwen2.5-7B-Instruct-Q4_K_M.gguf 1000 2048 "$MX"
run q38-27b ~/models/gguf/Qwen3.8-27B/Qwen3.8-27B-UD-Q4_K_M.gguf 1000 2048 "$MX"
run q3-8bfp8 ~/models/hfsnap/Qwen3-8B-FP8 1000 2048 "$MX"
run l31-8b ~/models/hfsnap/Llama-3.1-8B-Instruct 1000 2048 "$MX"
SLOTS=17 run q3-8b-d4k ~/models/gguf/Qwen3-8B/Qwen3-8B-Q8_0.gguf 4000 4400 "16+0,16+80,8+0,8+80,4+0,4+80"
SLOTS=17 run q25-7b-d4k ~/models/gguf/Qwen2.5-7B-Instruct/Qwen2.5-7B-Instruct-Q4_K_M.gguf 4000 4400 "16+0,16+80,8+0,8+80,4+0,4+80"
# DEC_ONE_RANGE_WG check: force splits (U rows' blocks rule off)
run q3-8b-or0 ~/models/gguf/Qwen3-8B/Qwen3-8B-Q8_0.gguf 1000 2048 "16+0,16+80,16+240" --toggle SHARPLIGHT_ATTN_DECODE_ONE_RANGE=0
echo done > $O/MATRIX_DONE
