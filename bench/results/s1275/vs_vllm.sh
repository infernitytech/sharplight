#!/bin/bash
# #1275: §346.2's serving and prefill comparison with vLLM 0.33 (CUTLASS linear / MoE backends), Qwen3-30B-A3B-NVFP4, RTX PRO 6000.
# LIMIT 10: the desktop session on this GPU (compositor, a browser) holds 6-7 % of the SMs at all times, above the gate's default 6.
export OUT_ROOT=$PWD/bench/results/s1275 MAX_LOAD=16 LIMIT=${LIMIT:-10} M=~/models/hfsnap
VLLM_SERVE_ARGS="--gpu-memory-utilization 0.6 --linear-backend cutlass --moe-backend cutlass" MODELS="q30nvfp4=$M/Qwen3-30B-A3B-NVFP4" \
  bench/s234_gate.sh serve serve_nvfp4
VLLM_ARGS="--gpu-util 0.6 --linear-backend cutlass --moe-backend cutlass" MODELS="q30nvfp4=$M/Qwen3-30B-A3B-NVFP4" bench/s234_gate.sh gap gap_nvfp4
python3 bench/s1021_summarize.py bench/results/s1275/serve_nvfp4
# natural instructions (prose; §343): MoE serving on random words moves with the greedy text's routing concentration
NATURAL=1 VLLM_SERVE_ARGS="--gpu-memory-utilization 0.6 --linear-backend cutlass --moe-backend cutlass" MODELS="q30nvfp4=$M/Qwen3-30B-A3B-NVFP4" \
  bench/s234_gate.sh serve serve_nvfp4_natural
python3 bench/s1021_summarize.py bench/results/s1275/serve_nvfp4_natural
