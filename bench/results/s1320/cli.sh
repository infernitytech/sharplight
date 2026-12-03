#!/bin/bash
# usage (repo root): cli.sh <rounds> [min rows...]: CPU --bench 512 of TinyLlama AQLM 1x16 per first GEMM row
# (SHARPLIGHT_CPU_CODEBOOK_GEMM_MIN_ROWS; 128 = before #1320 on NEON, 24 = after, 0 = dots only), interleaved (benchmarks §383)
S=samples/Sharplight.Cli/bin/Release/net11.0/sharplight; M=~/models/hf/quant/aqlm/TinyLlama-1.1B-AQLM-2Bit-1x16
export DOTNET_ROOT=${DOTNET_ROOT:-$(dirname "$(readlink -f "$(command -v dotnet)")")}
for r in $(seq 1 $1); do for t in ${@:2}; do
  SHARPLIGHT_CPU_CODEBOOK_GEMM_MIN_ROWS=$t $S $M --provider cpu --bench ${B:-512} > /tmp/s1320-cli.log 2>&1
  echo "cpu min=$t run=$r $(grep -ao 'prefill.*per run' /tmp/s1320-cli.log | tr -s ' ') $(grep -ao 'decode.*per run' /tmp/s1320-cli.log | tr -s ' ')"
done; done
