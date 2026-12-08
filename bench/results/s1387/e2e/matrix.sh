#!/bin/bash
# #1387 same-hour matrix row: Qwen3.8-27B AWQ-INT4, vLLM 0.33.0 (Marlin) then Sharplight CUDA pass 1, a SHARPLIGHT_NATIVE_MMQ_ZINT=0 pass
# (main's kernel form) and pass 2, each by bench/s1292/run.sh (s1251 protocol). Passes into $W/<label>; merge with best_pass.py.
set -u
R=$(cd "$(dirname "$0")/../../../.." && pwd)
W=${W:-$HOME/scratch/1387/matrix}
export MODELS=qwen27b ROWS=w4a16 VLLM_VENV=${VLLM_VENV:-$HOME/.venvs/vllm}
OUT_DIR=$W/vllm ENGINES=vllm "$R/bench/s1292/run.sh" cuda
OUT_DIR=$W/s1387-pass1 ENGINES=sharplight-cuda "$R/bench/s1292/run.sh" cuda
OUT_DIR=$W/zint0 SHARPLIGHT_NATIVE_MMQ_ZINT=0 ENGINES=sharplight-cuda "$R/bench/s1292/run.sh" cuda
OUT_DIR=$W/s1387-pass2 ENGINES=sharplight-cuda "$R/bench/s1292/run.sh" cuda
