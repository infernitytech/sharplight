#!/usr/bin/env bash
# yolov10n b1 on the CPU, per-op minima, interleaved base / new (#291, benchmarks §168; same as s161/ab.sh, cores configurable).
# usage: BASE=<other checkout> [CORES=8-15] bench/results/s168/ab.sh [rounds]
set -euo pipefail
: "${SHARPLIGHT_ONNX_MODELS:=$HOME/models/onnx}"; export SHARPLIGHT_ONNX_MODELS
out=$(dirname "$0")
dll=bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll
for r in $(seq 1 "${1:-3}"); do
  for b in base new; do
    d=$dll; [ "$b" = base ] && d=$BASE/$dll
    SHARPLIGHT_CPU_PROFILE=min SHARPLIGHT_CPU_THREADS=8 taskset -c "${CORES:-8-15}" dotnet "$d" \
      "$SHARPLIGHT_ONNX_MODELS/ref/yolov10n.json" cpu --batch 1 --runs 60 > "$out/$b.$r.txt" 2>&1
  done
done
