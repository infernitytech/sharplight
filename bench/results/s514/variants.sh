#!/bin/bash
# GPU min ms per variant "name:ENV=..,ENV=.." over the conv models (temporary XP_* knobs in ChooseConv, see docs/benchmarks.md).
B=$(git rev-parse --show-toplevel)/bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll
export SHARPLIGHT_ONNX_MODELS=${SHARPLIGHT_ONNX_MODELS:-~/models/onnx}
for mb in ${CELLS:-resnet50-v1-12:1 resnet50-v1-12:8 mobilenetv2-12:1 mobilenetv2-12:8 yolov10n:1 survey/densenet-9:1 survey/depth-anything-v2-base:1}; do
 for v in "$@"; do
  for e in warm timed; do
   r=$(env $(echo ${v#*:} | tr , ' ') timeout 600 dotnet $B $SHARPLIGHT_ONNX_MODELS/ref/${mb%:*}.json vulkan --batch ${mb#*:} --runs 60 --budget-s ${BUDGET:-3} 2>&1 | grep RESULT | python3 -c "import sys,json;d=json.loads(sys.stdin.read()[7:]);print(d['gpuMinMs'],d.get('parityOk'))")
  done
  echo "$mb ${v%%:*} $r"
 done
done
