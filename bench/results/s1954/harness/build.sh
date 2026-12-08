#!/bin/bash
# #1954 (copy of the #1953 harness build): builds a variant of the harness. usage: build.sh <name> BM BN WM WN STAGES MINB [NAME=VALUE ...]
# (K = 768, N = 2048, S = 8, planar NVFP4_GS, bf16 rows, tensor copies; nvcc of CUDA 13.x for compute_120f.)
cd "$(dirname "$0")"
n=$1 BM=$2 BN=$3 WM=$4 WN=$5 ST=$6 MINB=$7; shift 7
NVCC=${NVCC:-$HOME/.local/cuda-13.2/bin/nvcc}
mkdir -p out
{ for d in K=768 N=2048 Y_STRIDE=2048 S=8 MAXTILES=1200 X_TOKEN=0 EXPERT_BYTES=892928ull F4_MOE=1 F4_TMA=1 F4_WP=1 F4_GS=1 Y_BF16=1 \
    F4_BM=$BM F4_BN=$BN F4_WM=$WM F4_WN=$WN F4_STAGES=$ST F4_MINB=$MINB "$@"; do echo "#define ${d%%=*} ${d#*=}"; done; } > out/cfg_$n.h
nice $NVCC -O3 -std=c++17 -allow-unsupported-compiler -gencode arch=compute_120f,code=sm_120f -DCFG="\"out/cfg_$n.h\"" -o out/bin_$n moe_down.cu -lcuda -L$HOME/.nuget/packages/sharplight.cuda.runtime/0.3.3/runtimes/linux-x64/native -l:libnvrtc.so.13 -Xptxas -v 2>&1 | grep -E "error|registers|spill" | head -6
