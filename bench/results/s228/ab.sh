#!/usr/bin/env bash
# #425 A/B: main vs this branch, OnnxBench on CUDA, interleaved per model / batch / precision, 2 rounds.
# usage: ab.sh <main OnnxBench.dll> <branch OnnxBench.dll> <out.jsonl>
set -u
MAIN=$1; BRANCH=$2; OUT=$3
export SHARPLIGHT_ONNX_MODELS=${SHARPLIGHT_ONNX_MODELS:-~/models/onnx}
R=$SHARPLIGHT_ONNX_MODELS/ref
CASES=(
  "$R/zoo/raft-large.json 1"
  "$R/segformer-b0.json 1"
  "$R/segformer-b0.json 8"
  "$R/vit-base-patch16-224.json 1"
  "$R/vit-base-patch16-224.json 8"
  "$R/survey/maskrcnn-12.json 1"
)
for round in 1 2; do
  for c in "${CASES[@]}"; do
    set -- $c
    for prec in strict fast; do
      flag=""; [ $prec = fast ] && flag="--fast-precision"
      for build in main branch; do
        dll=$MAIN; [ $build = branch ] && dll=$BRANCH
        line=$(~/.dotnet/dotnet "$dll" "$1" cuda --batch "$2" --runs 30 $flag 2>/dev/null | grep '^RESULT' | sed 's/^RESULT //')
        echo "{\"round\":$round,\"build\":\"$build\",\"precision\":\"$prec\",\"result\":${line:-null}}" >> "$OUT"
      done
    done
  done
done
