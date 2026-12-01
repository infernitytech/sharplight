#!/usr/bin/env bash
# --expert-decode was removed in #473: run this with a build before it.
# Section 203: 64-token decode of Qwen3.6-35B-A3B with experts on disk, the disk layers' decode passes on the CPU (--expert-decode cpu) against
# the split between the CPU and the GPU (--expert-decode split) with this build's overlapped GPU share, and (optionally) a build whose split runs
# the GPU share before the CPU share (SERIAL=<cli>, as before #398). Prompt as in section 164 (2048-row passes, GPU prefill).
# CACHES (default "0.6G 4G"), ROUNDS (default 2).
# Usage: decode.sh <model.gguf> <prompt file> [out dir]
set -u
M=$1; P="$(cat "$2")"; R=${3:-bench/results/s203/decode}; mkdir -p "$R"
THIS=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
base=(--provider cuda --cpu-offload --gpu-mem 6 --ctx 4096 --chat -p "$P" -n 64 --experts-on-disk)
summary() { # log
  echo "$(grep -E '^prompt:' "$1") | $(grep -E '^experts on disk' "$1" | grep -o 'read [0-9.]* GB\|waited [0-9.]* s\|hit rate [0-9.]*%' | tr '\n' ' ')"
}
run() { # name, cli, cache, args...
  local name=$1 cli=$2 c=$3; shift 3
  nice -n 5 "$cli" "$M" "${base[@]}" --expert-cache "$c" "$@" > "$R/$name.log" 2>&1
  echo "$name $(summary "$R/$name.log")"
}
for round in $(seq 1 "${ROUNDS:-2}"); do
  for c in ${CACHES:-0.6G 4G}; do
    run r${round}_${c}_cpu "$THIS" "$c" --expert-decode cpu
    run r${round}_${c}_split "$THIS" "$c" --expert-decode split
    [ -n "${SERIAL:-}" ] && run r${round}_${c}_serial "$SERIAL" "$c" --expert-decode split
  done
done
