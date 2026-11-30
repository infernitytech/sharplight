#!/usr/bin/env bash
# usage: exact.sh model.json:batch ... — prints each output's full-precision error stats against the reference for
# SHARPLIGHT_CONV_CL_SCALED_SHARED=0 / stage / both / default; equal lines = the same outputs (#542 is bit-identical by design).
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet SHARPLIGHT_ONNX_MODELS=~/models/onnx
for mb in "$@"; do m=${mb%:*}; b=${mb#*:}
 for e in 0 stage both 1; do
  SHARPLIGHT_CONV_CL_SCALED_SHARED=$e dotnet bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll ~/models/onnx/ref/$m cuda --fast-precision --batch $b --runs 3 --budget-s 1 2>/dev/null | grep RESULT | \
   python3 -c "import json,sys; r=json.loads(sys.stdin.read()[7:]); print('$m b$b $e', [(o['MaxAbs'],o['MaxRel'],o['Rms']) for o in r['outputs']])"
 done; done
