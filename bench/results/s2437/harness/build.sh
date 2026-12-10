#!/bin/bash
# build.sh <out> <rows kernel file> [extra -D...]: harness of delta_chunk_prep_native.cu (PREP, default the repo's) + the rows kernel on
# Qwen3.8-27B shapes (HK 16, HV 48, DK = DV = 128, one part, bf16 o). Run: <out> <T> <runs> <reps> [o+state dump]; cmpo.py compares dumps.
# DCP_SOLVE_MMA=0 builds the #2312 solve for an A/B: ./build.sh old <rows> -DDCP_SOLVE_MMA=0
OUT=$1; RF=$2; shift 2
K=$(git rev-parse --show-toplevel)/src/Sharplight.Shaders/Kernels
~/.local/cuda-13.2/bin/nvcc -ccbin /usr/bin/g++-15 -O3 -std=c++17 -gencode arch=compute_120,code=sm_120 -lineinfo \
 -DPREP_FILE="\"${PREP:-$K/delta_chunk_prep_native.cu}\"" -DROWS_FILE="\"$RF\"" \
 -DHK=16 -DHV=48 -DDK=128 -DDV=128 -DVS0=10240 -DVS1=128 -DSCALE=0.088388346f -DPARTS=1 -DSROWS=2112 -DMULTI_SEQ=1 -DSNAPSHOT=1 -DCHUNK_MIN=64 -DPREP_HPW=3 -DG_TS=48 -DB_TS=48 \
 -DDCR_WARPS=4 -DDCR_KSPLIT=1 -DDCR_COR16=0 -DO16_MIN=17 -DO16_ALL=1 "$@" hrows.cu -o $OUT -lcuda -Xptxas -v 2>&1 | grep -E "error|registers|spill"
