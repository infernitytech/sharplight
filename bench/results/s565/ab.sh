#!/usr/bin/env bash
# #565: same cases as s538, plus raft-large under fast and reduced precision; summarize with summary.py ab.jsonl
# main vs branch OnnxBench on CUDA, interleaved, 2 rounds
MAIN=$1; BRANCH=$2; OUT=$3
export SHARPLIGHT_ONNX_MODELS=~/models/onnx
R=~/models/onnx/ref
CASES="zoo/raft-large.json zoo/raft-large.json:--fast-precision zoo/raft-large.json:--reduced-precision zoo/yolov8n.json zoo/convnext-tiny.json yolov10n.json segformer-b0.json mobilenetv2-12.json resnet50-v1-12.json survey/openunmix-vocals.json survey/maskrcnn-12-photo.json"
for round in 1 2; do for c in $CASES; do for build in main branch; do
  dll=$MAIN; [ $build = branch ] && dll=$BRANCH
  m=${c%%:*}; opt=""; [ "$m" != "$c" ] && opt=${c#*:}
  line=$(~/.dotnet/dotnet "$dll" "$R/$m" cuda --batch 1 --runs 30 $opt 2>/dev/null | grep '^RESULT' | sed 's/^RESULT //')
  echo "{\"round\":$round,\"build\":\"$build\",\"case\":\"$c\",\"result\":${line:-null}}" >> "$OUT"
done; done; done
