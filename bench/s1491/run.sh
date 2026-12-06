#!/bin/bash
# #1491 vision transformer matrix on this host: prepare once, then two passes of matrix.py and best_pass.py's merge.
# usage: bench/s1491/run.sh [prepare] [pass1] [pass2] [merge]      (no argument = all four steps)
# env: ORT_PY (python of the venv with onnxruntime-gpu 1.32 + tensorrt-cu13 10.16 + pillow + huggingface_hub; default ~/venvs/vitbench),
#      SHARPLIGHT_ONNX_MODELS (~/models/onnx), IMAGENET_VAL (Imagenette val), OUT (bench/results/s1491/<host>),
#      PASS_ROOT (scratch folder of the passes; $SHARPLIGHT_SCRATCH/s1491), MATRIX_ARGS (extra matrix.py arguments, e.g. "--models vit-b16").
# Venv (README "Setup"):
#   uv venv ~/venvs/vitbench -p 3.12 && uv pip install -p ~/venvs/vitbench onnxruntime-gpu==1.32.0 "tensorrt-cu13==10.16.1.11" onnx pillow huggingface_hub
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
HOST=$(hostname -s)
export ORT_PY=${ORT_PY:-$HOME/venvs/vitbench/bin/python}
# macOS (#1493): the `onnxruntime` wheel (CoreML EP) in ORT_PY; matrix.py / best_pass.py need numpy, which the system python3 lacks.
PY=python3
[ "$(uname)" = Darwin ] && PY=$ORT_PY
# OnnxBench's app host finds a dotnetup SDK (not in /usr/local/share/dotnet) only through DOTNET_ROOT
[ -z "${DOTNET_ROOT:-}" ] && command -v dotnet > /dev/null && DOTNET_ROOT=$(dirname "$(python3 -c 'import os,shutil;print(os.path.realpath(shutil.which("dotnet")))')") && export DOTNET_ROOT
OUT=${OUT:-$HERE/../results/s1491/$HOST}
PASS_ROOT=${PASS_ROOT:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1491}
STEPS=${*:-prepare pass1 pass2 merge}
for step in $STEPS; do
  case $step in
    prepare)
      nice -n 10 dotnet build "$HERE/../onnx/OnnxBench" -c Release -v q > /dev/null
      if [ "$(uname)" = Darwin ]; then  # no systemd; DINOv2-L's QDQ calibration (~20 GB) doesn't fit 16 GB: fetch qdq/ from #1491's host
        SHARPLIGHT_SCRATCH=${SHARPLIGHT_SCRATCH:-/tmp/sharplight} "$ORT_PY" "$HERE/prepare.py" ${PREPARE_ARGS:-}
      else
        SHARPLIGHT_SCRATCH=${SHARPLIGHT_SCRATCH:-/tmp/sharplight} systemd-run --user --scope -q -p MemoryMax=45G -p MemorySwapMax=0 \
          "$ORT_PY" "$HERE/prepare.py" ${PREPARE_ARGS:-}
      fi ;;
    pass*)
      mkdir -p "$PASS_ROOT/$step"
      "$PY" "$HERE/matrix.py" --out "$PASS_ROOT/$step/$HOST" ${MATRIX_ARGS:-} 2>&1 | tee "$PASS_ROOT/$step/$HOST.log" ;;
    merge)
      "$PY" "$HERE/best_pass.py" "$OUT" "$PASS_ROOT"/pass*/"$HOST" ;;
    *) echo "unknown step $step"; exit 1 ;;
  esac
done
