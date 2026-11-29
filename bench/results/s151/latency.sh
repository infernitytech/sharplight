#!/usr/bin/env bash
# Section 151: prediction distance and ranks with a latency per read (SHARPLIGHT_EXPERT_READ_LATENCY_US, a network volume), CPU.
# Usage: latency.sh <model.gguf> [out dir] [cache]
set -u
M=$1; R=${2:-bench/results/s151}; C=${3:-1.3G}; mkdir -p "$R"
CLI=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
P="Write a detailed essay about the history of the Roman Empire, its rise, its emperors, and its fall."
for lat in 2000 5000; do
  for v in "1 5 0" "1 8 0" "2 5 5" "2 8 5"; do
    set -- $v
    name=cpu_${C}_lat${lat}_ahead$1_r$2_r2$3
    env SHARPLIGHT_EXPERT_PREDICT_AHEAD=$1 SHARPLIGHT_EXPERT_PREDICT_RANKS=$2 SHARPLIGHT_EXPERT_PREDICT_RANKS2=$3 SHARPLIGHT_EXPERT_READ_LATENCY_US=$lat \
      "$CLI" "$M" --cpu --cpu-offload --gpu-mem 6 --experts-on-disk --expert-cache "$C" --ctx 4096 --chat -p "$P" -n 128 > "$R/$name.log" 2>&1
    echo "$name $(grep -E '^prompt:' "$R/$name.log" | sed 's/.*generated/generated/') | $(grep -E '^experts on disk' "$R/$name.log" | grep -o '[0-9]* misses\|read [0-9.]* GB\|waited [0-9.]* s' | tr '\n' ' ')"
  done
done
