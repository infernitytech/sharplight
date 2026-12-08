#!/bin/bash
# #1580: prefill of GGUF K-quant MoE models on CUDA — Sharplight with the expert-grouped int8 MMA GEMM (default on GeForce Ada),
# Sharplight with it off (SHARPLIGHT_NATIVE_MOE_INT8=0: gemm_cm2 as before) and llama.cpp CUDA, ROUNDS rounds each, through
# bench/s42_gap.sh (median of 5 prefills per length). Waits up to 20 min for a 1 min load average <= MAX_LOAD before each run.
# usage: OUT=dir NAME=label MODEL=file.gguf [LENS="512 2048 8192"] [ROUNDS=2] [MAX_LOAD=16] bench/s1580/run.sh
# env: LLAMA_BENCH (default $LLAMA_ROOT/runtime.llama-b11177-cuda12/llama-bench). Run from the repository root.
cd "$(dirname "$0")/.."
OUT=${OUT:?}; NAME=${NAME:?}; MODEL=${MODEL:?}; ROUNDS=${ROUNDS:-2}; MAX_LOAD=${MAX_LOAD:-16}
export LENS=${LENS:-"512 2048 8192"} LLAMA_BENCH=${LLAMA_BENCH:-$LLAMA_ROOT/runtime.llama-b11177-cuda12/llama-bench} SL_ARGS="--provider cuda"
quiet() { for i in $(seq 120); do awk "BEGIN{exit !($(cut -d' ' -f1 /proc/loadavg)<=$MAX_LOAD)}" && return; sleep 10; done; echo "never quiet"; }
for r in $(seq "$ROUNDS"); do
  quiet; uptime > "$OUT/load_${NAME}_int8_r$r.txt"; ./s42_gap.sh "$OUT" "${NAME}_int8_r$r" sharplight "$MODEL"
  quiet; uptime > "$OUT/load_${NAME}_off_r$r.txt"; SHARPLIGHT_NATIVE_MOE_INT8=0 ./s42_gap.sh "$OUT" "${NAME}_off_r$r" sharplight "$MODEL"
  quiet; uptime > "$OUT/load_${NAME}_llama_r$r.txt"; ./s42_gap.sh "$OUT" "${NAME}_r$r" llama "$MODEL"
done
