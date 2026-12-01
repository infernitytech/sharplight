#!/usr/bin/env bash
# usage: [PROVIDER=vulkan] [ROUNDS="1 2"] ab.sh <env> <env> ... -- [model:batch ...]   each env "VAR=val,VAR2=val" or "-" ("+" in a value is a comma)
set -u
cd "$(dirname "$0")/../../.."
export SHARPLIGHT_ONNX_MODELS=~/models/onnx
B=${DLL:-bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll}
E=(); while [ $# -gt 0 ] && [ "$1" != -- ]; do E+=("$1"); shift; done; [ $# -gt 0 ] && shift
L=("$@"); [ ${#L[@]} -eq 0 ] && L=(resnet50-v1-12.json:8 resnet50-v1-12.json:1 mobilenetv2-12.json:8 mobilenetv2-12.json:1 yolov10n.json:1 zoo/convnext-tiny.json:8 zoo/convnext-tiny.json:1)
for r in ${ROUNDS:-1 2}; do
for mb in "${L[@]}"; do
  m=${mb%:*}; b=${mb#*:}
  for e in "${E[@]}"; do
    envs=(); [ "$e" != "-" ] && IFS=, read -ra envs <<< "$e"; envs=("${envs[@]//+/,}")
    env "${envs[@]}" dotnet $B ~/models/onnx/ref/$m ${PROVIDER:-vulkan} ${PREC:---fast-precision} --batch $b --runs 60 --budget-s 6 ${EXTRA:-} 2>/dev/null | grep RESULT | \
      python3 -c "import json,sys; r=json.loads(sys.stdin.read()[7:]); print('r$r', '$m', 'b$b', '$e', 'min', r.get('minMs'), 'gpu', r.get('gpuMinMs'), 'rms', r.get('worstRms'), r.get('device'))"
  done
done; done
