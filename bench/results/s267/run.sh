#!/usr/bin/env bash
# Benchmarks §158.6 (#267): Q8_0 single rows, int-dot (Vulkan default) vs f32 (--exact-q8 1), 27B Q8_0 MTP on Vulkan.
# Usage: bench/results/s267/run.sh <model> <out dir> [rounds]
# Model: the GGUF (the .slm has no MTP head). On fedora-blackwell the NVIDIA GPU is Vulkan device 1 (RADV iGPU enumerates first): SHARPLIGHT_VK_DEVICES=1.
set -u
M=$1; OUT=$2; R=${3:-3}
B=$(cd "$(dirname "$0")/../../.." && pwd)
mkdir -p "$OUT/spec"
for r in $(seq 1 "$R"); do
  "$B/bench/SpecBench/bin/Release/net11.0/SpecBench" "$M" --drafts 0,1,3 --depths 47 > "$OUT/spec/intdot_r$r.txt" 2>&1
  "$B/bench/SpecBench/bin/Release/net11.0/SpecBench" "$M" --drafts 0,1,3 --depths 47 --exact-q8 1 > "$OUT/spec/f32_r$r.txt" 2>&1
done
for q in 0 1; do
  SHARPLIGHT_ROW_INVARIANT=4 "$B/bench/BatchBench/bin/Release/net11.0/BatchBench" "$M" --slots 4 --ctx 2048 --modes greedy \
    --sizes 1,2,3,4 --reps 100 --profile 1,4 --profile-mode greedy --exact-q8 $q > "$OUT/prof_ri4_q$q.txt" 2>&1
done
