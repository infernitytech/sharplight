#!/usr/bin/env bash
# #467 A/B: main vs this branch, OnnxBench on CUDA, interleaved per model / batch / precision (order swapped per round), 2 rounds.
# usage: ab.sh <main OnnxBench.dll> <branch OnnxBench.dll> <out.jsonl>
set -u
MAIN=$1; BRANCH=$2; OUT=$3
export SHARPLIGHT_ONNX_MODELS=${SHARPLIGHT_ONNX_MODELS:-~/models/onnx}
R=$SHARPLIGHT_ONNX_MODELS/ref
CASES=(
  "$R/zoo/raft-large.json 1"
  "$R/resnet50-v1-12.json 1"
  "$R/resnet50-v1-12.json 8"
  "$R/zoo/yolov8n.json 1"
  "$R/segformer-b0.json 1"
  "$R/segformer-b0.json 8"
)
for round in 1 2; do
  builds="main branch"; [ $round = 2 ] && builds="branch main"
  for c in "${CASES[@]}"; do
    set -- $c
    for prec in strict fast; do
      flag=""; [ $prec = fast ] && flag="--fast-precision"
      for build in $builds; do
        dll=$MAIN; [ $build = branch ] && dll=$BRANCH
        line=$(~/.dotnet/dotnet "$dll" "$1" cuda --batch "$2" --runs 30 $flag 2>/dev/null | grep '^RESULT' | sed 's/^RESULT //')
        echo "{\"round\":$round,\"build\":\"$build\",\"precision\":\"$prec\",\"batch\":$2,\"result\":${line:-null}}" >> "$OUT"
      done
    done
  done
done
