#!/bin/bash
# usage (repo root): batch.sh <rounds> [min rows...]: CPU step times by rows of TinyLlama AQLM 1x16 per first GEMM row
# (SHARPLIGHT_CPU_CODEBOOK_GEMM_MIN_ROWS, 0 = dots only), arms interleaved (benchmarks §383)
M=~/models/hf/quant/aqlm/TinyLlama-1.1B-AQLM-2Bit-1x16
for r in $(seq 1 $1); do for t in ${@:2}; do
  SHARPLIGHT_CPU_CODEBOOK_GEMM_MIN_ROWS=$t dotnet bench/BatchBench/bin/Release/net11.0/BatchBench.dll $M --provider cpu --sizes ${SIZES:-16,24,32,48,64} --modes no-logits --depth 64 --ctx 1024 2>&1 | grep -a "^| [0-9]" | sed "s/^/round=$r cpu min=$t /"
done; done
