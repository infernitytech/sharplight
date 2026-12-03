#!/bin/bash
# benchmarks §380 (#626): §287's per-family A/B on the RTX 4090 (Vulkan), from the repository root after building bench/BatchBench.
# Vulkan index 0 is CUDA GPU 0 on fedora-ws (check the `device:` line). ab/: ARMS="off MV MQ SK"; new/: ARMS="off NEW" ./run.sh new (after #626).
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json SHARPLIGHT_VK_DEVICES=${SHARPLIGHT_VK_DEVICES:-0}
export ARMS=${ARMS:-off MV MQ SK}
OUT=bench/results/s626/${1:-ab}
M=$HOME/models
bench/results/s517/ab.sh $OUT "q8b-q4km:$M/gguf/Qwen3-8B/Qwen3-8B-Q4_K_M.gguf:" "q8b-q8:$M/gguf/Qwen3-8B/Qwen3-8B-Q8_0.gguf:" \
  "q8b-q8exact:$M/gguf/Qwen3-8B/Qwen3-8B-Q8_0.gguf:--exact-q8 1" "l3b-q4km:$M/gguf/Llama-3.2-3B/Llama-3.2-3B-Instruct-Q4_K_M.gguf:"
# 16 slots: 64 x 1024 context does not fit next to the 14B's weights
SLOTS=16 SIZES=1,2,3,4,5,8,16 bench/results/s517/ab.sh $OUT "q14b-fp8:$M/hf/Qwen3-14B-FP8:"
