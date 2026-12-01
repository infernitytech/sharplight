#!/usr/bin/env bash
# benchmarks §280 (#608): measured arena placement per segment (default) vs §272's rule alone (SHARPLIGHT_ARENA_ALTERNATIVES=0) across
# the survey, and output identity (the same error per run in both arms; exact.sh against a build without #608 via BASE).
# Run from anywhere after dotnet build bench/onnx/OnnxBench -c Release.
cd "$(dirname "$0")/../../.."
R=bench/results/s608
S="yolo11n-face:1 yolov8n-seg:1 scrfd-10g:1 fasterrcnn-12-photo:1 maskrcnn-12-photo:1 dpt-hybrid-midas:1 yolov3-12:1 resnet101-duc-12:1 retinanet-9:1 ppocrv5-det:1"
REF=ref/survey ROUNDS=5 bench/results/s589/envab.sh "SHARPLIGHT_ARENA_ALTERNATIVES=0 -" $S > $R/ab.txt
REF=ref ROUNDS=5 bench/results/s589/envab.sh "SHARPLIGHT_ARENA_ALTERNATIVES=0 -" yolov10n:1 segformer-b0:1 >> $R/ab.txt
python3 bench/results/s603/summarize.py $R/ab.txt > $R/summary.txt
if [ -n "$BASE" ]; then
  REF=ref/survey bench/results/s574/exact.sh $BASE $S > $R/exact.txt 2>&1
  bench/results/s574/exact.sh $BASE yolov10n:1 segformer-b0:1 >> $R/exact.txt 2>&1
fi
