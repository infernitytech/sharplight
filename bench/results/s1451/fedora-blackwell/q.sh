#!/bin/bash
cd <repo>
export OUT_DIR=$HOME/scratch/s1451/quality LLAMA_DIR=$HOME/llama-ref/b12948 MODELS=qwen27b SHARPLIGHT_VK_DEVICES=0 GGML_VK_VISIBLE_DEVICES=0
ROWS="nvfp4 nvfp4-gguf" bench/s1292/quality.sh cuda
bench/s1292/quality.sh vulkan
echo "== q done"
