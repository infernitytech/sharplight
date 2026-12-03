#!/bin/bash
# usage (repo root): rows.sh <rounds>: CodebookMatMulTests.OneRowTime ([2048 x 5632] 1x65536, best of 50 µs per row count) with the
# row-block dots (SHARPLIGHT_CPU_CODEBOOK_GEMM_MIN_ROWS=0) against the GEMM on decoded panels (=1, from MatMulOp.GemmMinRows), interleaved (benchmarks §384)
D=tests/Sharplight.Cpu.Tests/bin/Release/net11.0/Sharplight.Cpu.Tests.dll
for r in $(seq 1 $1); do for v in 1 0; do
  SHARPLIGHT_BENCH=1 SHARPLIGHT_CPU_CODEBOOK_GEMM_MIN_ROWS=$v dotnet $D -method '*OneRowTime' 2>&1 | grep '1x65536' | sed "s/^/min=$v r=$r /"
done; done
