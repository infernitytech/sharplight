#!/usr/bin/env bash
# usage: [PREC=--reduced-precision] [B=1] prof.sh [VAR=val ...]   per-kernel Vulkan profile of mobilenetv2 (#906)
set -u
cd "$(dirname "$0")/../../.."
export SHARPLIGHT_ONNX_MODELS=~/models/onnx
env "$@" dotnet bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll ~/models/onnx/ref/${M:-mobilenetv2-12.json} vulkan ${PREC:---reduced-precision} --batch ${B:-1} --runs 60 --budget-s 6 --profile 2>/dev/null | grep RESULT | \
  python3 -c "import json,sys; r=json.loads(sys.stdin.read()[7:]); print('min', r.get('minMs'), 'gpu', r.get('gpuMinMs'), 'rms', r.get('worstRms')); print(r.get('profile'))"
