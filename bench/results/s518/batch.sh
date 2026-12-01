#!/bin/bash
# usage: batch.sh <rounds> <BatchBench dir before> <BatchBench dir after>: step times by rows, arms interleaved (benchmarks §243.4)
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json
M=~/models/hf/quant/aqlm/TinyLlama-1.1B-AQLM-2Bit-1x16
for r in $(seq 1 $1); do for p in vulkan cuda; do for arm in "$2" "$3"; do for s in 1,2,3,4,5,6,7,8,9,12 16,17,24,32,64; do
  dotnet "$arm/BatchBench.dll" $M --provider $p --sizes $s --modes no-logits --depth 64 --ctx 1024 2>&1 | grep -a "^| [0-9]" | sed "s/^/round=$r $p $(basename $arm) /"
done; done; done; done
