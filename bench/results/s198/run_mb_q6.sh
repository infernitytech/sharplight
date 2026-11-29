#!/bin/bash
# Q6_K at 1024 / 2048 rows: def (f16 GEMMs) vs nat (Q6_K on the int8 MMA GEMM), 2 interleaved rounds
cd "$(dirname "$0")"; export PATH=$HOME/.dotnet:$PATH
for r in 1 2; do for rows in 1024 2048; do
  TYPES=q6_k ROWS=$rows ./mb.sh def$r
  TYPES=q6_k ROWS=$rows ./mb.sh nat$r SHARPLIGHT_NATIVE_MMQ_MIN_ROWS=65 SHARPLIGHT_NATIVE_MMQ_FORMATS=q4_k,q5_k,q6_k,q8_0
done; done
echo done > run_mb_q6.done
