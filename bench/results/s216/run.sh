#!/usr/bin/env bash
# Benchmarks §216 (#156): matvec_sk_multi in the row-invariant buckets, this build against a base build.
# Usage: run.sh <base checkout> <out dir> <27B Q8_0 gguf> <27B FP8 dir> [rounds]   (Vulkan: set SHARPLIGHT_VK_DEVICES to the NVIDIA GPU's index)
set -u
BASE=$1; OUT=$2; Q8=$3; FP8=$4; R=${5:-3}
NEW=$(cd "$(dirname "$0")/../../.." && pwd)
# bench/ is not in Sharplight.slnx: build BatchBench and SpecBench explicitly in both checkouts, or this measures stale binaries.
for D in "$NEW" "$BASE"; do
  cmp "$D"/bench/{SpecBench,BatchBench}/bin/Release/net11.0/Sharplight.Shaders.dll || exit 1
done
cmp -s {"$NEW","$BASE"}/bench/SpecBench/bin/Release/net11.0/Sharplight.Shaders.dll && { echo "same build on both sides"; exit 1; }
mkdir -p "$OUT/spec" "$OUT/prof"
for r in $(seq 1 "$R"); do
  order="base new"; [ $((r % 2)) -eq 0 ] && order="new base"
  for b in $order; do
    D=$NEW; [ "$b" = base ] && D=$BASE
    for m in q8f32 fp8; do
      M=$FP8; X=""; [ "$m" = q8f32 ] && { M=$Q8; X="--exact-q8 1"; }
      # shellcheck disable=SC2086
      "$D/bench/SpecBench/bin/Release/net11.0/SpecBench" "$M" --drafts 0,1,3 --depths 47 $X > "$OUT/spec/${m}_${b}_r$r.txt" 2>&1
      # shellcheck disable=SC2086
      SHARPLIGHT_ROW_INVARIANT=4 "$D/bench/BatchBench/bin/Release/net11.0/BatchBench" "$M" --slots 4 --ctx 2048 --modes greedy \
        --sizes 1,2,3,4 --reps 100 --profile 1,2,4 --profile-mode greedy $X > "$OUT/prof/${m}_${b}_r$r.txt" 2>&1
    done
  done
done
