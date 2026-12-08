#!/bin/bash
cd <repo>
H=$(hostname -s)
for p in pass1 pass2; do
  export OUT_DIR=$HOME/scratch/s1451/$p/$H
  echo "== $p cuda $(date)"; nvidia-smi --query-gpu=power.draw,pstate,temperature.gpu --format=csv,noheader
  MODELS=qwen27b ROWS="nvfp4 nvfp4-gguf" ENGINES=sharplight-cuda bench/s1292/run.sh cuda
  echo "== $p vulkan $(date)"; nvidia-smi --query-gpu=power.draw,pstate,temperature.gpu --format=csv,noheader
  SHARPLIGHT_VK_DEVICES=0 MODELS=qwen27b ENGINES=sharplight-vulkan bench/s1292/run.sh vulkan
done
echo "== done $(date)"
