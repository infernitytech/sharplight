#!/bin/bash
# #2769: builds a variant of the decode harness. usage: build.sh <name> dual|down BM BN WM WN STAGES MINB [NAME=VALUE ...]
# (Qwen4-35B-A3B experts: dual = gate / up K 2048, N 512, bf16 rows, x per token; down = K 512, N 2048, f32 rows, x per item; planar NVFP4_GS,
# tensor copies; nvcc of CUDA 13.x for compute_120f.)
cd "$(dirname "$0")"
n=$1 form=$2 BM=$3 BN=$4 WM=$5 WN=$6 ST=$7 MINB=$8; shift 8
NVCC=${NVCC:-$HOME/.local/cuda-13.2/bin/nvcc}
mkdir -p out
if [ "$form" = dual ]; then shape="K=2048 N=512 Y_STRIDE=512 DUAL=1 X_TOKEN=1 Y_BF16=1 EXPERT_BYTES=591872ull"
else shape="K=512 N=2048 Y_STRIDE=2048 DUAL=0 X_TOKEN=0 EXPERT_BYTES=598016ull"; fi
{ for d in $shape S=8 MAXTILES=600 F4_MOE=1 F4_TMA=1 F4_WP=1 F4_GS=1 \
    F4_BM=$BM F4_BN=$BN F4_WM=$WM F4_WN=$WN F4_STAGES=$ST F4_MINB=$MINB "$@"; do echo "#define ${d%%=*} ${d#*=}"; done; } > out/cfg_$n.h
nice $NVCC -O3 -std=c++17 -allow-unsupported-compiler -gencode arch=compute_120f,code=sm_120f -DCFG="\"out/cfg_$n.h\"" -o out/bin_$n decode_moe.cu -lcuda -Xptxas -v 2>&1 | grep -E "error|registers|spill" | head -6
