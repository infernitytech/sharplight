#!/bin/bash
export PATH=~/.dotnet:$PATH DOTNET_ROOT=~/.dotnet SHARPLIGHT_ONNX_MODELS=~/models/onnx
B=$(git rev-parse --show-toplevel)/bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll
for rep in 1 2; do
for spec in "vit-base-patch16-224 1 " "vit-base-patch16-224 1 --no-split-f16" "vit-base-patch16-224 8 --no-split-f16" "mobilenetv2-12 8 --fast-precision"; do
 set -- $spec; m=$1; b=$2; mode=$3
 for cw in derived 0; do
  if [ $cw = 0 ]; then export SHARPLIGHT_CONCURRENT_WORKGROUPS=0; else unset SHARPLIGHT_CONCURRENT_WORKGROUPS; fi
  r=$(timeout 600 dotnet $B ~/models/onnx/ref/$m.json cuda --batch $b --runs 60 $mode 2>&1 | grep RESULT | python3 -c "import sys,json;d=json.loads(sys.stdin.read()[7:]);print(d.get('gpuMinMs'),d.get('medMs'))")
  echo "$rep $m b$b ${mode:-strict} cw=$cw $r"
 done
done; done
