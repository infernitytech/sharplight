#!/bin/bash
# #671: interleaved serving A/B of SHARPLIGHT_STEP_SHAPE_PRICED=1 (priced, default) vs 0 (pad wherever possible), 16 streams.
# usage: ab.sh <name> <model> <pairs> [extra server args...]   (each arm: one server start, ROUNDS rounds; arms alternate on,off,...)
# env: FIRST_PAIR (number of the first pair, default 1), PORT, ROUNDS (2), LOADGEN_PY (~/venvs/vllm python with httpx).
HERE="$(cd "$(dirname "$0")" && pwd)"; B="$HERE/../../.."
NAME=$1; MP=$2; PAIRS=${3:-2}; shift 3; F=${FIRST_PAIR:-1}
export OUT_DIR=$HERE/serve LOADGEN_PY=${LOADGEN_PY:-$HOME/venvs/vllm/bin/python} ROUNDS=${ROUNDS:-2}
mkdir -p "$OUT_DIR"
for P in $(seq "$F" $((F + PAIRS - 1))); do
  for ARM in 1 0; do
    TAG=${NAME}_p${ARM}_$P
    cat /proc/loadavg > "$OUT_DIR/$TAG.load0"
    SHARPLIGHT_STEP_SHAPE_PRICED=$ARM SHARPLIGHT_STEP_PROFILE=$OUT_DIR/$TAG.steps.csv \
      "$B/bench/s16_serve.sh" sharplight "$TAG" "$MP" 16 "$@"
    cat /proc/loadavg > "$OUT_DIR/$TAG.load1"
  done
done
echo ab-done
