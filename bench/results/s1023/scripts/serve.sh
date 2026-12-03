#!/bin/bash
# docs/benchmarks.md §330.2 (#1023): serving at 16 / 64 / 128 streams, Sharplight f16 KV vs f8e4m3_b32 vs vLLM --kv-cache-dtype fp8 (and bf16),
# per model in that order, gated by bench/s234_gate.sh. env: M (model dir root), PASS (output suffix).
cd "$(dirname "$0")/../../../.."
M=${M:-$HOME/models/hfsnap}; P=${PASS:-a}
export OUT_ROOT=$PWD/bench/results/s1023 CONCS="16 64 128" ROUNDS=${ROUNDS:-3} MAX_LOAD=${MAX_LOAD:-200}
for X in qwen3-8b-fp8=$M/Qwen3-8B-FP8 q8nvfp4=$M/Qwen3-8B-FP4; do
  N=${X%%=*}
  MODELS=$X ENGINES=sharplight SL_SERVE_ARGS="--kv-type f16 --max-queue 4096" bench/s234_gate.sh serve ${N}_slf16_$P
  MODELS=$X ENGINES=sharplight SL_SERVE_ARGS="--kv-type f8e4m3_b32 --max-queue 4096" bench/s234_gate.sh serve ${N}_slf8_$P
  MODELS=$X ENGINES=vllm VLLM_SERVE_ARGS="--kv-cache-dtype fp8 --gpu-memory-utilization 0.6" bench/s234_gate.sh serve ${N}_vllmfp8_$P
  MODELS=$X ENGINES=vllm VLLM_SERVE_ARGS="--kv-cache-dtype bfloat16 --gpu-memory-utilization 0.6" bench/s234_gate.sh serve ${N}_vllmbf16_$P
done
echo SERVEDONE
