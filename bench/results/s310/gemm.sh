#!/bin/zsh
# gemm_sg throughput on the Metal device (#788): GemmThroughputTests (explicit) with the simdgroup-matrix path (SHARPLIGHT_GEMM_TM=0,
# what M1-M4 run). Pass kernel variants as SHARPLIGHT_GEMM_SG_MACROS, e.g. the pre-#788 form:
#   SHARPLIGHT_GEMM_SG_MACROS=SG_TBM=64,SG_TBN=128,SG_LAYOUT=0,SG_DB=0 ./gemm.sh
# Build first: dotnet build tests/Sharplight.Metal.Tests -c Release. Tests run serially (-parallel none): parallel runs share the GPU.
cd "${SHARPLIGHT_REPO:-$(git rev-parse --show-toplevel)}/tests/Sharplight.Metal.Tests"
SHARPLIGHT_GEMM_TM=0 dotnet bin/Release/net11.0/Sharplight.Metal.Tests.dll -method "*GemmThroughput*" -explicit only -showLiveOutput \
  -parallel none "$@" 2>&1 | grep -E "TFLOPS|Fail|rror" | sed -E 's/.*\[OUTPUT\] //'
