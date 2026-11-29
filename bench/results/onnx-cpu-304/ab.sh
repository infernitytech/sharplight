#!/bin/bash
# §172 A/B (#304): onnx-cpu-289/ab.sh (R-CNN photo references, vit, resnet50), 8 threads pinned to one CCD (CORES, default 8-15).
# 3 interleaved rounds of this build (sl), another build (sl@main) and onnxruntime CPU (ort-cpu), 8 threads pinned to CORES.
# usage: ab.sh <out.jsonl>   env: NEW / BASE = OnnxBench.dll of the two builds, ORT_PYTHON = python with the onnxruntime CPU wheel,
#        TAG = extra field written to every row (e.g. the tier when SHARPLIGHT_CPU_ISA=avx2 is set)
OUT=${1:-ab.jsonl}
export SHARPLIGHT_ONNX_MODELS=${SHARPLIGHT_ONNX_MODELS:-~/models/onnx}
R=$SHARPLIGHT_ONNX_MODELS/ref; C=${CORES:-8-15}
H=$(cd "$(dirname "$0")/../../onnx" && pwd)
NEW=${NEW:-$H/OnnxBench/bin/Release/net11.0/OnnxBench.dll}
BASE=${BASE:?OnnxBench.dll of the baseline build}
DOTNET=${DOTNET:-dotnet}; PY=${ORT_PYTHON:-python3}; TAG=${TAG:-default}
for r in 0 1 2; do
for m in "survey/fasterrcnn-12-photo.json 1 10" "survey/maskrcnn-12-photo.json 1 10" "vit-base-patch16-224.json 1 20" "vit-base-patch16-224.json 8 10" "resnet50-v1-12.json 1 40" "resnet50-v1-12.json 8 20" "resnet50-v1-12.json 16 10"; do
set -- $m
for e in sl sl@main ort-cpu; do
  case $e in
    sl) o=$(SHARPLIGHT_CPU_THREADS=8 taskset -c $C $DOTNET $NEW $R/$1 cpu --runs $3 --batch $2 2>&1);;
    sl@main) o=$(SHARPLIGHT_CPU_THREADS=8 taskset -c $C $DOTNET $BASE $R/$1 cpu --runs $3 --batch $2 2>&1);;
    ort-cpu) o=$(taskset -c $C $PY $H/ort_latency.py $R/$1 cpu --runs $3 --batch $2 --threads 8 2>&1);;
  esac
  echo "$o" | grep RESULT | tail -1 | cut -c8- | python3 -c "import sys,json;j=json.load(sys.stdin);j.pop('profile',None);j.pop('outputs',None);j.update(round=$r,engine='$e',manifest='$1',batch=$2,tag='$TAG');print(json.dumps(j))" >> $OUT
done; done; done
