#!/usr/bin/env bash
# Section 163: the same runs as gpu.sh with another build's CLI (round 13, main before #269), for the baseline of prefill and decode.
# CACHES (default "0.6G 4G"), ROUNDS (default 2). Usage: main.sh <other build's sharplight> <model.gguf> <prompt file> [out dir]
set -u
CLI=$1; M=$2; P="$(cat "$3")"; R=${4:-bench/results/s163/main}; mkdir -p "$R"
base=(--provider cuda --cpu-offload --gpu-mem 6 --ctx 4096 --chat -p "$P")
for round in $(seq 1 "${ROUNDS:-2}"); do
  for c in ${CACHES:-0.6G 4G}; do
    name=r${round}_${c}_main
    nice -n 5 "$CLI" "$M" "${base[@]}" -n 64 --experts-on-disk --expert-cache "$c" > "$R/$name.log" 2>&1
    echo "$name $(grep -E '^prompt:' "$R/$name.log") | $(grep -E '^experts on disk' "$R/$name.log" | grep -o '[0-9]* misses\|read [0-9.]* GB\|waited [0-9.]* s' | tr '\n' ' ')"
  done
done
