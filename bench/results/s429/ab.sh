#!/usr/bin/env bash
# #429 A/B: block-split rows written by the producing split-f16 GEMM (default) vs the split pass (SHARPLIGHT_GEMM_SPLIT_COPY=0),
# strict precision, alternated over ROUNDS rounds. usage: ab.sh <provider> [batches...]   (needs SHARPLIGHT_ONNX_MODELS)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
BENCH=$HERE/../../onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll
P=${1:-cuda}; shift || true
for round in $(seq 1 ${ROUNDS:-3}); do
for m in ref/vit-base-patch16-224.json ref/zoo/convnext-tiny.json; do
  for b in "${@:-1 8}"; do
    for mode in on off; do
      if [ $mode = off ]; then export SHARPLIGHT_GEMM_SPLIT_COPY=0; else unset SHARPLIGHT_GEMM_SPLIT_COPY; fi
      dotnet "$BENCH" "$SHARPLIGHT_ONNX_MODELS/$m" "$P" --batch $b ${EXTRA:-} --runs 60 --budget-s 8 2>/dev/null | grep RESULT | \
        python3 -c "import json,sys; r=json.loads(sys.stdin.read()[7:]); print('r$round', '$m', 'b$b', '$mode', 'min', r.get('minMs'), 'med', r.get('medMs'), 'gpuMin', r.get('gpuMinMs'), 'rms', r.get('worstRms'), 'ok', r.get('parityOk'))"
    done
  done
done
done
