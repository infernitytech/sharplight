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
OUT=${OUT:-$HERE/../results/s1491/$HOST}
PASS_ROOT=${PASS_ROOT:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1491}
STEPS=${*:-prepare pass1 pass2 merge}
for step in $STEPS; do
  case $step in
    prepare)
      nice -n 10 dotnet build "$HERE/../onnx/OnnxBench" -c Release -v q > /dev/null
      SHARPLIGHT_SCRATCH=${SHARPLIGHT_SCRATCH:-/tmp/sharplight} systemd-run --user --scope -q -p MemoryMax=45G -p MemorySwapMax=0 \
        "$ORT_PY" "$HERE/prepare.py" ;;
    pass*)
      mkdir -p "$PASS_ROOT/$step"
      python3 "$HERE/matrix.py" --out "$PASS_ROOT/$step/$HOST" ${MATRIX_ARGS:-} 2>&1 | tee "$PASS_ROOT/$step/$HOST.log" ;;
    merge)
      python3 "$HERE/best_pass.py" "$OUT" "$PASS_ROOT"/pass*/"$HOST" ;;
    *) echo "unknown step $step"; exit 1 ;;
  esac
done
