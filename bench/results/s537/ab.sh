#!/usr/bin/env bash
# main vs branch OnnxBench on CUDA, interleaved, 2 rounds, fast matrix precision (#537); extra arguments go to OnnxBench
MAIN=$1; BRANCH=$2; OUT=$3; shift 3
export SHARPLIGHT_ONNX_MODELS=~/models/onnx
R=~/models/onnx/ref
CASES="zoo/raft-large.json zoo/yolov8n.json zoo/convnext-tiny.json yolov10n.json segformer-b0.json mobilenetv2-12.json resnet50-v1-12.json survey/openunmix-vocals.json survey/maskrcnn-12-photo.json"
for round in 1 2; do for c in $CASES; do for build in main branch; do
  dll=$MAIN; [ $build = branch ] && dll=$BRANCH
  line=$(~/.dotnet/dotnet "$dll" "$R/$c" cuda --batch 1 --runs 30 --fast-precision "$@" 2>/dev/null | grep '^RESULT' | sed 's/^RESULT //')
  echo "{\"round\":$round,\"build\":\"$build\",\"case\":\"$c\",\"result\":${line:-null}}" >> "$OUT"
done; done; done
