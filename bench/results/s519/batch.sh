#!/bin/bash
# usage (repo root): batch.sh <rounds> [min rows...]: step times by rows per first panel row (0 = codebook kernels only), arms interleaved (benchmarks §243.5)
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json
M=~/models/hf/quant/aqlm/TinyLlama-1.1B-AQLM-2Bit-1x16
for r in $(seq 1 $1); do for p in cuda vulkan; do for t in ${@:2}; do
  SHARPLIGHT_CODEBOOK_PANEL_MIN_ROWS=$t dotnet bench/BatchBench/bin/Release/net11.0/BatchBench.dll $M --provider $p --sizes ${SIZES:-9,10,12,14,16,17,20,24,32,48,64,96,128} --modes no-logits --depth 64 --ctx 1024 2>&1 | grep -a "^| [0-9]" | sed "s/^/round=$r $p min=$t /"
done; done; done
