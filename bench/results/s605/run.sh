#!/usr/bin/env bash
# benchmarks §279 (#605): the arena placement rules of §271 / §272 / #597 under CUDA graph edges (#603) across the survey.
# Needs the experiment switches: git apply --exclude=src/Sharplight.Cuda/CudaSegment.cs bench/results/s597/variants.patch, then
# dotnet build bench/onnx/OnnxBench -c Release (revert the patch afterwards; it is not for main).
cd "$(dirname "$0")/../../.."
R=bench/results/s605
A="SHARPLIGHT_ARENA_FRESH_ANCESTORS=0 - SHARPLIGHT_ARENA_SETTLED_MODE=direct SHARPLIGHT_ARENA_SETTLED_MODE=direct,fallback"
REF=ref/survey ROUNDS=10 bench/results/s589/envab.sh "$A" yolo11n-face:1 yolov8n-seg:1 > $R/heads.txt
REF=ref ROUNDS=5 bench/results/s589/envab.sh "$A" yolov10n:1 segformer-b0:1 > $R/ref.txt
REF=ref/survey ROUNDS=5 bench/results/s589/envab.sh "$A" scrfd-10g:1 fasterrcnn-12-photo:1 maskrcnn-12-photo:1 dpt-hybrid-midas:1 \
  yolov3-12:1 resnet101-duc-12:1 retinanet-9:1 ppocrv5-det:1 > $R/survey.txt
REF=ref/survey ROUNDS=5 bench/results/s589/envab.sh "SHARPLIGHT_ARENA_FRESH_ANCESTORS=0 -" fasterrcnn-12-photo:1 resnet101-duc-12:1 retinanet-9:1 > $R/confirm.txt
cat $R/heads.txt $R/ref.txt $R/survey.txt | python3 bench/results/s603/summarize.py /dev/stdin > $R/summary.txt
