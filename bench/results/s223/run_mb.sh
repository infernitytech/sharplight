#!/bin/bash
# interleaved A/B: new (defaults, int8 MMA GEMM from 65 rows) / old (SHARPLIGHT_NATIVE_MMQ_MIN_ROWS=256, f16 GEMMs below), 2 rounds
cd "$(dirname "$0")"
for r in 1 2; do for rows in ${ROWSLIST:-80 96 128 192 256}; do
  ROWS=$rows ./mb.sh old$r SHARPLIGHT_NATIVE_MMQ_MIN_ROWS=256
  ROWS=$rows ./mb.sh new$r
done; done
echo done > run_mb.done
