#!/usr/bin/env bash
# usage: exact.sh [dir/]model:batch ... — full-precision error stats against the reference with SHARPLIGHT_CONV_CL_SCALED_CONCAT=0 / 1
# (fast precision, CUDA); equal lines = the same outputs (#567 is bit-identical by design). paths under ~/models/onnx/ref (e.g. survey/u2netp:1).
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet SHARPLIGHT_ONNX_MODELS=~/models/onnx
for mb in "$@"; do m=${mb%:*}; b=${mb#*:}; m=ref/$m
 for e in 0 1; do
  SHARPLIGHT_CONV_CL_SCALED_CONCAT=$e dotnet bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll ~/models/onnx/$m.json cuda --fast-precision --batch $b --runs 3 --budget-s 1 2>/dev/null | grep RESULT | \
   python3 -c "import json,sys; r=json.loads(sys.stdin.read()[7:]); print('$m b$b $e', r['stage'], [(o['MaxAbs'],o['MaxRel'],o['Rms']) for o in r.get('outputs',[])])"
 done; done
