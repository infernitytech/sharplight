#!/bin/bash
# §151 A/B: 3 interleaved rounds of this build (sl), another build (sl@main) and onnxruntime CPU (ort-cpu), 8 threads pinned to cores 14-21.
# usage: ab.sh <out.jsonl>   env: NEW / BASE = OnnxBench.dll of the two builds, ORT_PYTHON = python with the onnxruntime CPU wheel
OUT=${1:-s151.jsonl}
export SHARPLIGHT_ONNX_MODELS=${SHARPLIGHT_ONNX_MODELS:-~/models/onnx}
R=$SHARPLIGHT_ONNX_MODELS/ref; C=${CORES:-14-21}
H=$(cd "$(dirname "$0")/../../onnx" && pwd)
NEW=${NEW:-$H/OnnxBench/bin/Release/net11.0/OnnxBench.dll}
BASE=${BASE:?OnnxBench.dll of the baseline build}
DOTNET=${DOTNET:-dotnet}; PY=${ORT_PYTHON:-python3}
for r in 0 1 2; do
for m in "survey/fasterrcnn-12.json 1 10" "survey/maskrcnn-12.json 1 10" "vit-base-patch16-224.json 1 20" "vit-base-patch16-224.json 8 10" "resnet50-v1-12.json 1 20" "resnet50-v1-12.json 8 20"; do
set -- $m
for e in sl sl@main ort-cpu; do
  case $e in
    sl) o=$(SHARPLIGHT_CPU_THREADS=8 taskset -c $C $DOTNET $NEW $R/$1 cpu --runs $3 --batch $2 2>&1);;
    sl@main) o=$(SHARPLIGHT_CPU_THREADS=8 taskset -c $C $DOTNET $BASE $R/$1 cpu --runs $3 --batch $2 2>&1);;
    ort-cpu) o=$(taskset -c $C $PY $H/ort_latency.py $R/$1 cpu --runs $3 --batch $2 --threads 8 2>&1);;
  esac
  echo "$o" | grep RESULT | tail -1 | cut -c8- | python3 -c "import sys,json;j=json.load(sys.stdin);j.pop('profile',None);j.pop('outputs',None);j.update(round=$r,engine='$e',manifest='$1',batch=$2);print(json.dumps(j))" >> $OUT
done; done; done
