#!/bin/bash
# Queue 3 of #671 (a temporary local build, not committed): the priced arm with pads before the prices are measured
# (SL671_PAD_UNPRICED=1 made StepShapePrice.Pays true until Priced), three servers, to test whether the r2 regime follows r1's two
# unpadded early steps.
cd "$(dirname "$0")"
M=~/models/gguf/Qwen3-8B/Qwen3-8B-Q8_0.gguf
export OUT_DIR=$PWD/serve LOADGEN_PY=$HOME/venvs/vllm/bin/python ROUNDS=2
for P in 1 2 3; do
  TAG=qwen3-8b-q8-early_p1_$P
  SL671_PAD_UNPRICED=1 SHARPLIGHT_STEP_SHAPE_PRICED=1 SHARPLIGHT_STEP_PROFILE=$OUT_DIR/$TAG.steps.csv ../../s16_serve.sh sharplight "$TAG" "$M" 16
done
echo queue3-done
