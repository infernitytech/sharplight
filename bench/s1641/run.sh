#!/bin/bash
# #1641: prefill of GGUF Q4_K_M MoE models on CUDA — Sharplight with Q6_K experts on the expert-grouped int8 MMA GEMM (this checkout)
# against a build of the previous main (MAIN: a checkout whose samples/Sharplight.Cli is built; Q6_K experts on gemm_cm2), ROUNDS
# rounds each, through bench/s42_gap.sh (median of 5 prefills per length). Waits up to 20 min for a 1 min load average <= MAX_LOAD.
# usage: OUT=dir NAME=label MODEL=file.gguf MAIN=dir [LENS="512 2048 8192"] [ROUNDS=2] [MAX_LOAD=16] bench/s1641/run.sh
cd "$(dirname "$0")/.."
OUT=${OUT:?}; NAME=${NAME:?}; MODEL=${MODEL:?}; MAIN=${MAIN:?}; ROUNDS=${ROUNDS:-2}; MAX_LOAD=${MAX_LOAD:-16}
export LENS=${LENS:-"512 2048 8192"} SL_ARGS="--provider cuda"
quiet() { for i in $(seq 120); do awk "BEGIN{exit !($(cut -d' ' -f1 /proc/loadavg)<=$MAX_LOAD)}" && return; sleep 10; done; echo "never quiet"; }
for r in $(seq "$ROUNDS"); do
  quiet; uptime > "$OUT/load_${NAME}_q6_r$r.txt"; ./s42_gap.sh "$OUT" "${NAME}_q6_r$r" sharplight "$MODEL"
  quiet; uptime > "$OUT/load_${NAME}_main_r$r.txt"; "$MAIN/bench/s42_gap.sh" "$OUT" "${NAME}_main_r$r" sharplight "$MODEL"
done
