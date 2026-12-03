#!/usr/bin/env bash
# Benchmarks §158.8 (#470): Q8_0 single rows on Vulkan, int-dot with the multi-output q / k / v launch (mmvq_multi, the default) against
# int-dot with separate launches (SHARPLIGHT_INTDOT_MULTI_MATVEC=0, as in §158.7) and f32 (--exact-q8 1), RTX 4090.
# Usage: SHARPLIGHT_VK_DEVICES=<gpu> bench/results/s470/run.sh <models dir> <out dir> [rounds]
# The order of the three forms rotates between rounds.
set -u
M=$1; OUT=$2; R=${3:-4}
B=$(cd "$(dirname "$0")/../../.." && pwd)
mkdir -p "$OUT"
run() {   # form, invariant rows, model, sizes, extra args
  local form=$1 ri=$2 f=$3 sizes=$4; shift 4
  local q=0 multi=1
  case $form in f32) q=1 ;; sep) multi=0 ;; esac
  SHARPLIGHT_INTDOT_MULTI_MATVEC=$multi SHARPLIGHT_ROW_INVARIANT=$ri "$B/bench/BatchBench/bin/Release/net11.0/BatchBench" "$f" --slots 4 --ctx 2048 \
    --modes greedy --reps 100 --sizes "$sizes" --exact-q8 $q "$@"
}
forms=(multi sep f32)
for m in Qwen3-8B Qwen3-14B; do
  f=$M/$m/$m-Q8_0.gguf
  for r in $(seq 1 "$R"); do
    for i in 0 1 2; do
      form=${forms[$(( (i + r - 1) % 3 ))]}
      run "$form" 4 "$f" 1,2,3,4 > "$OUT/${m}_ri4_${form}_r$r.txt" 2>&1
      run "$form" 0 "$f" 1 > "$OUT/${m}_ri0_${form}_r$r.txt" 2>&1
    done
  done
  for form in multi sep; do
    run "$form" 4 "$f" 1,2,3,4 --profile 1,4 --profile-mode greedy > "$OUT/${m}_prof_ri4_$form.txt" 2>&1
  done
done
