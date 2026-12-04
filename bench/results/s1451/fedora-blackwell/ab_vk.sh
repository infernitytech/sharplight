#!/bin/bash
cd <repo>
H=$(hostname -s)
for r in q4_k_m q8_0 nvfp4-gguf; do
  echo "== ab $r llama $(date)"
  OUT_DIR=$HOME/scratch/s1451/ab-vk/$H GGML_VK_VISIBLE_DEVICES=0 LLAMA_DIR=$HOME/llama-ref/b12948 MODELS=qwen27b ROWS=$r ENGINES=llama-vulkan bench/s1292/run.sh vulkan
  echo "== ab $r sharplight $(date)"
  OUT_DIR=$HOME/scratch/s1451/ab-vk/$H SHARPLIGHT_VK_DEVICES=0 MODELS=qwen27b ROWS=$r ENGINES=sharplight-vulkan bench/s1292/run.sh vulkan
done
echo "== ab done $(date)"
