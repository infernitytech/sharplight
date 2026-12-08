#!/bin/bash
# usage: build.sh <out> [extra -D...]
OUT=$1; shift
~/.local/cuda-13.2/bin/nvcc -ccbin /usr/bin/g++-15 -O3 -std=c++17 -gencode arch=compute_120,code=sm_120 -lineinfo -DKERNEL_FILE='"'"$(git rev-parse --show-toplevel)"'/src/Sharplight.Shaders/Kernels/conv_tokens_native.cu"' \
 -DC=10240 -DKS=4 -DXS=10240 -DACT_SILU=1 -DHAS_BIAS=0 -DMULTI_SEQ=1 -DSNAPSHOT=1 -DCONV_ARRIVALS=1 -DQ_C0=0 -DK_C0=2048 -DHK=16 -DDK=128 -DPARTS=1 -DSROWS=2112 \
 -DNORM_Q=1 -DEPS_Q=1E-06 -DNORM_K=1 -DEPS_K=1E-06 -DQK_F32_ROWS=64 -DX16_ALL=1 "$@" harness.cu -o $OUT -lcuda -Xptxas -v 2>&1 | grep -E "error|registers|spill" | head
