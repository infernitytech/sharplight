#!/usr/bin/env bash
# usage: multi.sh "envA" "envB" ... -- model:batch ...
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet SHARPLIGHT_ONNX_MODELS=~/models/onnx
V=(); while [ "$1" != "--" ]; do V+=("$1"); shift; done; shift
for r in ${ROUNDS:-1 2}; do for mb in "$@"; do m=${mb%:*}; b=${mb#*:}
 for e in "${V[@]}"; do envs=(); [ "$e" != "-" ] && IFS=, read -ra envs <<< "$e"
  env "${envs[@]}" dotnet bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll ~/models/onnx/ref/$m cuda --fast-precision --batch $b --runs 60 --budget-s 6 2>/dev/null | grep RESULT | \
   python3 -c "import json,sys; r=json.loads(sys.stdin.read()[7:]); print('r$r', '$m', 'b$b', '$e', 'min', r.get('minMs'), 'gpu', r.get('gpuMinMs'), 'rms', '%.3g'%r.get('worstRms'))"
 done; done; done
