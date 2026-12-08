#!/bin/bash
# #1961 same-hour prefill (bench/s1251_matrix.sh protocol: ppN of N random tokens, 2,048 rows per pass, REPS 3) on Qwen3-8B-FP4,
# vLLM then Sharplight; label = $1 (e.g. main / branch). RTX 5090 (9031898e6dc8).
cd "$(dirname "$0")/../../.."
L=${1:-run}; M=${M:-$HOME/models/hfsnap/Qwen3-8B-FP4}
export CTXS=${CTXS:-"4096 8192 32768"} REPS=3 OUT_DIR=$PWD/bench/results/s1961/same VLLM_VENV=$HOME/.venvs/vllm
[ "${SKIP_VLLM:-0}" = 1 ] || bench/s1251_matrix.sh vllm qwen8b-fp4-$L "$M"
bench/s1251_matrix.sh sharplight-cuda qwen8b-fp4-$L "$M"
