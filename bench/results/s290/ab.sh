#!/bin/bash
# #674: interleaved serving A/B of the chunk rule fix (this checkout's Release CLI, arm "fix") against main's (BASE_SERVER, arm "main"),
# 16 streams, §114 / §289 procedure (bench/s16_serve.sh, two rounds per server start), each server with a step profile.
# usage: ab.sh <name> <model> <pairs> [extra server args...]
# env: BASE_SERVER (main's sharplight executable), FIRST_PAIR (1), PORT, ROUNDS (2), LOADGEN_PY (~/venvs/vllm python with httpx).
HERE="$(cd "$(dirname "$0")" && pwd)"; B="$HERE/../../.."
NAME=$1; MP=$2; PAIRS=${3:-2}; shift 3; F=${FIRST_PAIR:-1}
: "${BASE_SERVER:?set BASE_SERVER to the sharplight executable of main}"
export OUT_DIR=$HERE/serve LOADGEN_PY=${LOADGEN_PY:-$HOME/venvs/vllm/bin/python} ROUNDS=${ROUNDS:-2}
FIX_SERVER=$B/samples/Sharplight.Cli/bin/Release/net11.0/sharplight
mkdir -p "$OUT_DIR"
for P in $(seq "$F" $((F + PAIRS - 1))); do
  for ARM in fix main; do
    TAG=${NAME}_${ARM}_$P
    if [ "$ARM" = fix ]; then SRV=$FIX_SERVER; else SRV=$BASE_SERVER; fi
    cat /proc/loadavg > "$OUT_DIR/$TAG.load0"
    SHARPLIGHT_SERVER=$SRV SHARPLIGHT_STEP_PROFILE=$OUT_DIR/$TAG.steps.csv "$B/bench/s16_serve.sh" sharplight "$TAG" "$MP" 16 "$@"
    cat /proc/loadavg > "$OUT_DIR/$TAG.load1"
  done
done
echo ab-done
