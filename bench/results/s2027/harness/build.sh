#!/bin/bash
# #2027 (copy of s1958): build the rotating-weights harness for one shape. usage: build.sh <out> <kernel .cu> K N DUAL [extra -D flags]
#   e.g. build.sh b src/Sharplight.Shaders/Kernels/gemm_fp8_native.cu 4096 12288 1 -DF8N_BM=64 -DF8N_BN=64 -DF8N_KSW=340 -DF8N_KS=2
# env: MSA / MSB (row counts, default 64 / 48), CHECK_T (row count checked against the reference, default 64). Run from the repository root.
H="$(cd "$(dirname "$0")" && pwd)"
export PATH=/usr/local/cuda/bin:$PATH
o=$1; kf=$(realpath "$2"); k=$3; n=$4; d=$5; shift 5
nvcc -O3 -arch=sm_120 -std=c++17 -diag-suppress 177 -DK=$k -DN=$n -DDUAL=$d -DKFILE="\"$kf\"" -DMS_A=${MSA:-64} -DMS_B=${MSB:-48} \
  -DCHECK_T=${CHECK_T:-64} -DT_MAX=128 -DSUSTAIN=300 "$@" "$H/bench_fp8.cu" -o "$o" -lcuda -lnvidia-ml
