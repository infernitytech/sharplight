#!/usr/bin/env bash
# usage: ab.sh <envA> <envB> [model:batch ...]  each env "VAR=val,VAR2=val" or "-"
set -u
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet SHARPLIGHT_ONNX_MODELS=~/models/onnx
B=${DLL:-bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll}
A=$1; Bv=$2; shift 2
L=("$@"); [ ${#L[@]} -eq 0 ] && L=(resnet50-v1-12.json:8 resnet50-v1-12.json:1 mobilenetv2-12.json:8 yolov10n.json:1 zoo/convnext-tiny.json:8)
for r in ${ROUNDS:-1 2}; do
for mb in "${L[@]}"; do
  m=${mb%:*}; b=${mb#*:}
  for e in "$A" "$Bv"; do
    envs=(); [ "$e" != "-" ] && IFS=, read -ra envs <<< "$e"
    env "${envs[@]}" dotnet $B ~/models/onnx/ref/$m cuda --fast-precision --batch $b --runs 60 --budget-s 6 ${EXTRA:-} 2>/dev/null | grep RESULT | \
      python3 -c "import json,sys; r=json.loads(sys.stdin.read()[7:]); print('r$r', '$m', 'b$b', '$e', 'min', r.get('minMs'), 'gpu', r.get('gpuMinMs'), 'rms', r.get('worstRms'))"
  done
done; done
