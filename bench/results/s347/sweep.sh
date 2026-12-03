#!/bin/bash
# Issue #1024 (docs/benchmarks.md section 340): TTFT / ITL Pareto of the serving step-budget knobs against vLLM, gated runs of
# bench/s234_gate.sh serve. usage: sweep.sh <pass name> [variant ...]   env: MODELS (default "qwen3-8b-fp8 llama-3.1-8b-bf16")
# A variant is name=server args ("vllm" runs vLLM; itl<ms> = --max-itl-ms <ms>). Results:
# bench/results/s347/<pass>/<variant>/serve_<engine>_<model>_c<N>_r<R>.json. SHARPLIGHT_SERVER: the server build (default this checkout's).
cd "$(dirname "$0")/../../.."
P=$1; shift
declare -A V=(
  [base]=""
  [rows16]="--toggle SHARPLIGHT_STEP_ROWS_PER_SEQUENCE=16"
  [rows96]="--toggle SHARPLIGHT_STEP_ROWS_PER_SEQUENCE=96"
  [step512]="--step-tokens 512"
  [step256]="--step-tokens 256"
  [floorfull]="--toggle SHARPLIGHT_STEP_FLOOR_WAVES=full"
  [chunk64]="--prefill-chunk 64"
)
[ $# -gt 0 ] || set -- vllm base rows16 rows96 step512 step256 floorfull chunk64
for X in "$@"; do
  if [[ $X == *=* ]]; then V[${X%%=*}]=${X#*=}; X=${X%%=*}; fi
  if [[ $X == itl* && -z ${V[$X]+x} ]]; then V[$X]="--max-itl-ms ${X#itl}"; fi
  if [ "$X" = vllm ]; then E=vllm; else E=sharplight; fi
  MODELS=${MODELS:-"qwen3-8b-fp8 llama-3.1-8b-bf16"} ENGINES=$E SL_SERVE_ARGS="${V[$X]}" OUT_ROOT=$PWD/bench/results/s347/$P \
    bench/s234_gate.sh serve $X
done
