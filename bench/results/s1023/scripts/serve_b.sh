#!/bin/bash
# Second pass (#1023): the Sharplight configurations and vLLM fp8 again (pass a's NVFP4 f16-KV run was host-stalled: GPU 25-40 % busy).
cd "$(dirname "$0")/../../../.."
M=${M:-$HOME/models/hfsnap}; P=${PASS:-b}
export OUT_ROOT=$PWD/bench/results/s1023 CONCS="16 64 128" ROUNDS=${ROUNDS:-3} MAX_LOAD=${MAX_LOAD:-200}
for X in q8nvfp4=$M/Qwen3-8B-FP4 qwen3-8b-fp8=$M/Qwen3-8B-FP8; do
  N=${X%%=*}
  MODELS=$X ENGINES=sharplight SL_SERVE_ARGS="--kv-type f16 --max-queue 4096" bench/s234_gate.sh serve ${N}_slf16_$P
  MODELS=$X ENGINES=sharplight SL_SERVE_ARGS="--kv-type f8e4m3_b32 --max-queue 4096" bench/s234_gate.sh serve ${N}_slf8_$P
  MODELS=$X ENGINES=vllm VLLM_SERVE_ARGS="--kv-cache-dtype fp8 --gpu-memory-utilization 0.6" bench/s234_gate.sh serve ${N}_vllmfp8_$P
done
echo SERVEDONE
