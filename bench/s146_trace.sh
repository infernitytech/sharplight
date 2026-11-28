#!/bin/bash
# Greedy 48 tokens of Gemma 4 31B after section 140's 923-token chat prompt on Vulkan (docs/benchmarks.md section 146): q8_0 caches on `fe`
# (default), on the old kernels (SHARPLIGHT_ATTN_FE_Q8=0: `fa` at head size 256, the per-(head, query) kernel at 512) and f16 caches.
# usage: s146_trace.sh <out dir> <gguf> <prompt file>
HERE="$(cd "$(dirname "$0")" && pwd)"; OUT=${1:?out dir}; MODEL=${2:?gguf}; PROMPT="$(cat "${3:?prompt file}")"
mkdir -p "$OUT"
CLI=$HERE/../samples/Sharplight.Cli/bin/Release/net11.0/sharplight
run() { local name=$1; shift; env "$@" "$CLI" "$MODEL" --provider vulkan --ctx 2048 $KVARGS --chat -n 48 -p "$PROMPT" --trace "$OUT/trace_$name.json" > "$OUT/trace_$name.txt" 2>&1; }
KVARGS="--kv-type q8_0" run q8_0_fe X=1
KVARGS="--kv-type q8_0" run q8_0_old SHARPLIGHT_ATTN_FE_Q8=0
KVARGS="" run f16 X=1
