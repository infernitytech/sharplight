#!/bin/bash
# #1986 same-hour prefill (bench/s1251_matrix.sh protocol: ppN of N random tokens, 2,048 rows per pass, REPS 3) on Qwen3-8B-FP4, RTX PRO 6000
# Max-Q (fedora-blackwell): vLLM, Sharplight (this checkout's Release CLI, defaults), Sharplight with SHARPLIGHT_NATIVE_FP4_SK=0, vLLM again.
# label = $1 (e.g. pro6000). Files in bench/results/s1986/same; summary: python3 bench/s1251_summarize.py bench/results/s1986/same
cd "$(dirname "$0")/../../.."
L=${1:-pro6000}; M=${M:-$HOME/models/hf/Qwen3-8B-FP4}
export CTXS=${CTXS:-"4096 8192 32768"} REPS=3 OUT_DIR=$PWD/bench/results/s1986/same VLLM_VENV=$HOME/.venvs/vllm
bench/s1251_matrix.sh vllm qwen8b-fp4-$L-a "$M"
bench/s1251_matrix.sh sharplight-cuda qwen8b-fp4-$L "$M"
SHARPLIGHT_NATIVE_FP4_SK=0 bench/s1251_matrix.sh sharplight-cuda qwen8b-fp4-$L-sk0 "$M"
bench/s1251_matrix.sh vllm qwen8b-fp4-$L-b "$M"
