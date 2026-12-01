#!/usr/bin/env bash
# usage: exact.sh <other OnnxBench.dll> model:batch ... — prints each output's full-precision error stats against the reference for
# another build (A, e.g. main) and this checkout (B) on CUDA under fast precision; equal lines = the same outputs.
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet SHARPLIGHT_ONNX_MODELS=~/models/onnx
A=$1; shift; B=bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll
for mb in "$@"; do m=${mb%:*}; b=${mb#*:}
 for arm in A B; do [ $arm = A ] && dll=$A || dll=$B
  dotnet $dll ~/models/onnx/${REF:-ref}/$m.json cuda --fast-precision --batch $b --runs 3 --budget-s 1 2>/dev/null | grep RESULT | \
   python3 -c "import json,sys; r=json.loads(sys.stdin.read()[7:]); print('$m b$b $arm', [(o['MaxAbs'],o['MaxRel'],o['Rms']) for o in r['outputs']])"
 done; done
