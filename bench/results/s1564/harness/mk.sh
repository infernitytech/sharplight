#!/bin/bash
export PATH=/usr/local/cuda-13.2/bin:$PATH CUDA_HOME=/usr/local/cuda-13.2
# mk.sh variant "extra flags": o / dn / q,k,v / dual gate,up of the 256 x 128 tile (4 x 2 warps, 3 stages), NVFP4_GS planar weights.
# Patched kernel: patch -o kern.cu ../../../../src/Sharplight.Shaders/Kernels/gemm_fp4_native.cu experiments.patch, then pass -DKERN=\"kern.cu\".
v=$1; X=$2; B="-DF4_TMA=1 -DF4_WP=1 -DF4_WG=1 $X"
NVFLAGS="$B" bash build.sh o_$v 4096 4096 256 128 4 2 3 1 0 1 > log_o_$v 2>&1 &
NVFLAGS="$B" bash build.sh dn_$v 12288 4096 256 128 4 2 3 1 0 1 > log_dn_$v 2>&1 &
NVFLAGS="$B" bash build.sh qkv_$v 4096 6144 256 128 4 2 3 1 0 1 > log_qkv_$v 2>&1 &
NVFLAGS="$B" bash build.sh gu_$v 4096 12288 256 128 4 2 3 1 1 1 > log_gu_$v 2>&1 &
wait; grep -h spill log_*_$v | sort | uniq -c
