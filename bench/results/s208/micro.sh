#!/bin/bash
# usage: micro.sh <vulkan|cuda> <f16|bf16> ["rows ..."]   (Sharplight.Vulkan.Tests built in Release; from the repository root)
# strict: the default (f16 activations); full: MatrixPrecision.Full; simt: Full without the split form (f32 SIMT GEMM).
for ROWS in ${3:-32 64 128 512 2048}; do
  for prec in strict full simt; do
    p=$prec; G=1; [ $prec = simt ] && { p=full; G=0; }
    SHARPLIGHT_GEMM_SPLIT_F16=$G SHARPLIGHT_MATRIX_PRECISION=$p SHARPLIGHT_TEST_PROVIDER=$1 SHARPLIGHT_BENCH=1 SHARPLIGHT_BENCH_TYPES=$2 \
    SHARPLIGHT_BENCH_SHAPES="896,4864;4864,896;4096,14336;14336,4096;4096,4096" SHARPLIGHT_BENCH_COPIES=2 SHARPLIGHT_BENCH_ROWS=$ROWS SHARPLIGHT_VK_DEVICES=${DEV:-0} \
    dotnet run --project tests/Sharplight.Vulkan.Tests -c Release --no-build -- -method "*BenchTests.MatMulPrefill" -showLiveOutput 2>&1 \
      | grep -oE "BENCH matmul.*|.*Exception.*" | sort -u | sed "s/^/$1 $prec /"
  done
done
