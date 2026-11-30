#!/usr/bin/env bash
# Benchmarks §158.7 (#403): Q8_0 single rows, int-dot (Vulkan default) vs f32 (--exact-q8 1) on an RTX 4090.
# Usage: SHARPLIGHT_VK_DEVICES=<gpu> bench/results/s403/run.sh <models dir> <out dir> [rounds]
# The order of the two forms alternates between rounds (round 1: int-dot first).
set -u
M=$1; OUT=$2; R=${3:-4}
B=$(cd "$(dirname "$0")/../../.." && pwd)
mkdir -p "$OUT"
batch() { SHARPLIGHT_ROW_INVARIANT=$1 "$B/bench/BatchBench/bin/Release/net11.0/BatchBench" "$2" --slots 4 --ctx 2048 --modes greedy --reps 100 "${@:3}"; }
for m in Qwen3-8B Qwen3-14B; do
  f=$M/$m/$m-Q8_0.gguf
  for r in $(seq 1 "$R"); do
    if ((r % 2)); then qs="0 1"; else qs="1 0"; fi
    for q in $qs; do
      batch 4 "$f" --sizes 1,2,3,4 --exact-q8 $q > "$OUT/${m}_ri4_q${q}_r$r.txt" 2>&1
      batch 0 "$f" --sizes 1 --exact-q8 $q > "$OUT/${m}_ri0_q${q}_r$r.txt" 2>&1
    done
  done
  for q in 0 1; do
    batch 4 "$f" --sizes 1,2,3,4 --profile 1,4 --profile-mode greedy --exact-q8 $q > "$OUT/${m}_prof_ri4_q$q.txt" 2>&1
  done
done
for r in $(seq 1 "$R"); do
  if ((r % 2)); then qs="0 1"; else qs="1 0"; fi
  for q in $qs; do
    "$B/bench/SpecBench/bin/Release/net11.0/SpecBench" "$M/Raon-1-nano/raon-1-nano-Q8_0_MTP.gguf" --drafts 0,1,3 --depths 47 --exact-q8 $q > "$OUT/raon_spec_q${q}_r$r.txt" 2>&1
  done
done
