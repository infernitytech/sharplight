#!/bin/bash
# A/B of DeviceInfo.ConcurrentWorkgroups on CUDA: derived (unset) vs 0 (the old discrete default), interleaved.
export PATH=~/.dotnet:$PATH DOTNET_ROOT=~/.dotnet SHARPLIGHT_ONNX_MODELS=~/models/onnx
B=$(git rev-parse --show-toplevel)/bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll
for m in resnet50-v1-12 mobilenetv2-12 vit-base-patch16-224 yolov10n; do
 for mode in "" "--no-split-f16" "--fast-precision"; do
  for b in 1 8; do
   for cw in derived 0; do
    if [ $cw = 0 ]; then export SHARPLIGHT_CONCURRENT_WORKGROUPS=0; else unset SHARPLIGHT_CONCURRENT_WORKGROUPS; fi
    r=$(timeout 600 dotnet $B ~/models/onnx/ref/$m.json cuda --batch $b --runs 40 $mode 2>&1 | grep RESULT | python3 -c "import sys,json;d=json.loads(sys.stdin.read()[7:]);print(d.get('gpuMinMs'),d.get('medMs'),d.get('parityOk'))" 2>&1)
    echo "$m b$b ${mode:-strict} cw=$cw $r"
   done
  done
 done
done
