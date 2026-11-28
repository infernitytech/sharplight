#!/usr/bin/env bash
# Section 151: next-layer prediction against two layers ahead (SHARPLIGHT_EXPERT_PREDICT_AHEAD=2) on the CPU, at the drive's speed and
# with the reads limited to an emulated slower drive (SHARPLIGHT_EXPERT_READ_LIMIT_MBPS). Usage: ahead.sh <model.gguf> [out dir] [cache]
set -u
M=$1; R=${2:-bench/results/s151}; C=${3:-1.3G}; mkdir -p "$R"
CLI=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
P="Write a detailed essay about the history of the Roman Empire, its rise, its emperors, and its fall."
for limit in 0 1000 500; do
  for v in "1 0" "2 3" "2 5"; do
    set -- $v
    name=cpu_${C}_limit${limit}_ahead$1_r2$2
    env SHARPLIGHT_EXPERT_PREDICT_AHEAD=$1 SHARPLIGHT_EXPERT_PREDICT_RANKS2=$2 SHARPLIGHT_EXPERT_READ_LIMIT_MBPS=$limit \
      "$CLI" "$M" --cpu --cpu-offload --gpu-mem 6 --experts-on-disk --expert-cache "$C" --ctx 4096 --chat -p "$P" -n 128 > "$R/$name.log" 2>&1
    echo "$name $(grep -E '^prompt:' "$R/$name.log" | sed 's/.*generated/generated/') | $(grep -E '^experts on disk' "$R/$name.log" | sed 's/.*misses, //')"
  done
done
