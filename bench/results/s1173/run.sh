#!/usr/bin/env bash
# #1173 (docs/benchmarks/1173.md): single-row decode steps on Vulkan with the dual gate / up int-dot matvec writing the down projection's
# q8_1 rows (`q8`, the default) against the next matvec's own quantize_q8_1 launch (`sep`, SHARPLIGHT_INT_DOT_DUAL_Q8=0) and against
# the f32 matvec for Q8_0 single rows (`f32`, --exact-q8 1; Q8_0 models only). The order of the forms rotates between rounds.
# Usage: SHARPLIGHT_VK_DEVICES=<gpu> bench/results/s1173/run.sh <models dir> <out dir> [rounds]
set -u
M=$1; OUT=$2; R=${3:-3}
B=$(cd "$(dirname "$0")/../../.." && pwd)
mkdir -p "$OUT"
run() {   # form, model file, extra args
  local form=$1 f=$2; shift 2
  local q=0 y8=1
  case $form in f32) q=1 ;; sep) y8=0 ;; esac
  SHARPLIGHT_INT_DOT_DUAL_Q8=$y8 SHARPLIGHT_ROW_INVARIANT=0 "$B/bench/BatchBench/bin/Release/net11.0/BatchBench" "$f" --slots 4 --ctx 2048 \
    --modes greedy --reps 100 --sizes 1 --exact-q8 $q "$@"
}
for spec in Qwen3-8B/Qwen3-8B-Q8_0 Qwen3-14B/Qwen3-14B-Q8_0 Qwen3-8B/Qwen3-8B-Q4_K_M Qwen3-0.6B/Qwen3-0.6B-Q8_0 Llama-3.2-1B/Llama-3.2-1B-Instruct-Q8_0; do
  m=${spec#*/}; f=$M/$spec.gguf
  forms=(q8 sep f32)
  case $m in *Q4_K*) forms=(q8 sep) ;; esac
  n=${#forms[@]}
  for r in $(seq 1 "$R"); do
    for i in $(seq 0 $((n - 1))); do
      form=${forms[$(( (i + r - 1) % n ))]}
      run "$form" "$f" > "$OUT/${m}_${form}_r$r.txt" 2>&1
    done
  done
  for form in q8 sep; do
    run "$form" "$f" --profile 1 --profile-mode greedy > "$OUT/${m}_prof_$form.txt" 2>&1
  done
done
