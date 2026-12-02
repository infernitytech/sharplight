#!/usr/bin/env bash
# Section 331 (#474): is spare VRAM worth a second expert-cache tier? Qwen3.6-35B-A3B with experts on disk on CUDA at --gpu-mem 6
# (the placement of sections 203 / 230), the 0.6G and 4G caches, an expert trace of the 4G run, and the replay of that trace with
# the cache grown by the VRAM the placement leaves idle during decode (the streamed bank, the [load] / [stream] lines).
# Usage: tier.sh <model.gguf> <prompt file> [out dir]
set -u
M=$1; P="$(cat "$2")"; R=${3:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s331}; mkdir -p "$R"
CLI=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
base=(--provider cuda --cpu-offload --gpu-mem 6 --ctx 4096 --chat -p "$P" -n 64 --experts-on-disk)
SHARPLIGHT_LOAD_TIMING=1 SHARPLIGHT_EXPERT_TRACE="$R/trace_4G.txt" nice -n 5 "$CLI" "$M" "${base[@]}" --expert-cache 4G > "$R/placement_4G.log" 2>&1
for c in 0.6G 4G; do
  nice -n 5 "$CLI" "$M" "${base[@]}" --expert-cache "$c" > "$R/cache_$c.log" 2>&1
  echo "$c: $(grep -aE '^prompt:' "$R/cache_$c.log") | $(grep -aE '^experts on disk \(' "$R/cache_$c.log")"
done
# Cache fractions: the caches actually made (0.8 / 4.2 GiB of 16.8 GiB), alone and with the 0.46 GiB bank added.
python3 bench/expert_cache_sim.py "$R/trace_4G.txt" --fractions 0.048,0.075,0.25,0.277 --policies frequency --predict 5
