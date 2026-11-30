#!/usr/bin/env bash
# #428: each #69 switch alone, alternated. usage: ab4.sh <provider> <rounds> [batches...]  (EXTRA=--fast-precision for the fast form)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
BENCH=$HERE/../../onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll
P=${1:-vulkan} ROUNDS=${2:-3}; shift; shift
[ $# -gt 0 ] || set -- 1 8
for m in ref/vit-base-patch16-224.json ref/zoo/convnext-tiny.json; do
  for b in "$@"; do
    for round in $(seq "$ROUNDS"); do
      for mode in on off nonarrow nonorm; do
        unset SHARPLIGHT_NORM_SPLIT_COPY SHARPLIGHT_SPLIT_ROWS_NARROW
        case $mode in off|nonorm) export SHARPLIGHT_NORM_SPLIT_COPY=0;; esac
        case $mode in off|nonarrow) export SHARPLIGHT_SPLIT_ROWS_NARROW=0;; esac
        dotnet "$BENCH" "$SHARPLIGHT_ONNX_MODELS/$m" "$P" --batch $b ${EXTRA:-} --runs 60 --budget-s 5 2>/dev/null | grep RESULT | \
          python3 -c "import json,sys; r=json.loads(sys.stdin.read()[7:]); print('${EXTRA:-strict} $m', 'b$b', '$mode', 'min', r.get('minMs'), 'med', r.get('medMs'), 'gpuMin', r.get('gpuMinMs'), 'rms', r.get('worstRms'), 'ok', r.get('parityOk'))"
      done
    done
  done
done
