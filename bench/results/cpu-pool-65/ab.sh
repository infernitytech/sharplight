#!/bin/bash
# §153 A/B: 3 interleaved rounds of this build (sl) and another build (base), 8 threads pinned to cores $CORES (default 40-47).
# Prints per-op minima of the pooling ops (SHARPLIGHT_CPU_PROFILE=min) and the run minimum / median per model.
# usage: ab.sh <out.jsonl>   env: NEW / BASE = OnnxBench.dll of the two builds, DOTNET = dotnet host
OUT=${1:-ab.jsonl}
export SHARPLIGHT_ONNX_MODELS=${SHARPLIGHT_ONNX_MODELS:-~/models/onnx}
R=$SHARPLIGHT_ONNX_MODELS/ref; C=${CORES:-40-47}
H=$(cd "$(dirname "$0")/../../onnx" && pwd)
NEW=${NEW:-$H/OnnxBench/bin/Release/net11.0/OnnxBench.dll}
BASE=${BASE:?OnnxBench.dll of the baseline build}
DOTNET=${DOTNET:-dotnet}
for r in 0 1 2; do
for m in "resnet50-v1-12.json 1 40" "resnet50-v1-12.json 8 10" "yolov10n.json 1 40" "mobilenetv2-12.json 1 40"; do
set -- $m
for e in sl base; do
  dll=$NEW; [ $e = base ] && dll=$BASE
  o=$(SHARPLIGHT_CPU_PROFILE=min SHARPLIGHT_CPU_THREADS=8 taskset -c $C $DOTNET $dll $R/$1 cpu --runs $3 --batch $2 2>&1)
  pools=$(echo "$o" | grep -E '^  Pool\.cl[^ ]* +[0-9.]+ ms' | awk '{printf "%s%s=%s", (NR>1?",":""), $1, $2}')
  echo "$o" | grep RESULT | tail -1 | cut -c8- | python3 -c "import sys,json;j=json.load(sys.stdin);p='$pools';print(json.dumps(dict(round=$r,engine='$e',manifest='$1',batch=$2,minMs=j['minMs'],medMs=j['medMs'],parityOk=j['parityOk'],pools={k:float(v) for k,v in (x.split('=') for x in p.split(',') if x)})))" >> $OUT
done; done; done
