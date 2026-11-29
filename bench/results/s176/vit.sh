#!/bin/bash
# §176 (#305): ViT-B/16 (onnx survey) end to end, this build vs a baseline OnnxBench.dll, interleaved, 8 threads pinned to CORES.
# usage: vit.sh <baseline OnnxBench.dll> [rounds] > out.jsonl   env: CORES (default 16-23), SHARPLIGHT_ONNX_MODELS (default ~/models/onnx)
BASE=${1:?OnnxBench.dll of the baseline build}; ROUNDS=${2:-3}; C=${CORES:-16-23}
export SHARPLIGHT_ONNX_MODELS=${SHARPLIGHT_ONNX_MODELS:-~/models/onnx}; R=$SHARPLIGHT_ONNX_MODELS/ref; H=$(cd "$(dirname "$0")/../../onnx" && pwd)
NEW=$H/OnnxBench/bin/Release/net11.0/OnnxBench.dll; DOTNET=${DOTNET:-dotnet}
for r in $(seq 1 $ROUNDS); do
  for b in "1 20" "8 10"; do
    set -- $b
    for e in sl sl@main; do
      dll=$NEW; [ $e = sl@main ] && dll=$BASE
      SHARPLIGHT_CPU_THREADS=8 taskset -c $C $DOTNET $dll $R/vit-base-patch16-224.json cpu --runs $2 --batch $1 2>&1 | grep RESULT | tail -1 | cut -c8- \
        | python3 -c "import sys,json;j=json.load(sys.stdin);j.pop('profile',None);j.pop('outputs',None);j.update(round=$r,engine='$e',batch=$1);print(json.dumps(j))"
    done
  done
done
