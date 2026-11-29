#!/bin/bash
# interleaved A/B: def (lowering defaults) / nat (int8 MMA GEMM for Q4_K/Q5_K/Q6_K from 65 rows) per row count, 2 rounds
cd "$(dirname "$0")"; export PATH=$HOME/.dotnet:$PATH
for r in 1 2; do for rows in 80 96 128 192 256 512; do
  ROWS=$rows ./mb.sh def$r
  ROWS=$rows ./mb.sh nat$r SHARPLIGHT_NATIVE_MMQ_MIN_ROWS=65 SHARPLIGHT_NATIVE_MMQ_FORMATS=q4_k,q5_k,q6_k,q8_0
done; done
echo done > run_mb.done
