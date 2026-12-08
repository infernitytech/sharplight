#!/bin/bash
# #1961: mk.sh variant "extra flags" — the Qwen3-8B-FP4 prompt GEMMs in the engine's tile forms (planar NVFP4_GS, tensor copies, producer
# warpgroup): dual gate / up [4096 -> 12288] x 2 with the FP4 row store (F4_QOUT, 256 x 128, 2 x 4 warps), down [12288 -> 4096] and
# o [4096 -> 4096] with the residual add (F4_RES, 256 x 128, 4 x 2 warps), q / k / v as one [4096 -> 6144] on the 256-row tile (qkv) and
# the 128-row tile (qkv128, 2 x 4 warps, 4 stages), o and down on the 128-row tile too (o128, dn128; #1986). Stream-K: mk.sh sk "-DF4_SKARGS=1 -DF4_SK=1".
# Hosts whose gcc is newer than nvcc accepts (fedora-blackwell): add "-ccbin g++-15" to the flags and set CUDA_HOME.
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.2}; export PATH=$CUDA_HOME/bin:$PATH
v=$1; X=$2; B="-DF4_TMA=1 -DF4_WP=1 -DF4_WG=1 $X"
NVFLAGS="$B -DF4_QOUT=1" bash build.sh gu_$v 4096 12288 256 128 2 4 3 1 1 1 > log_gu_$v 2>&1 &
NVFLAGS="$B -DF4_RES=1" bash build.sh dn_$v 12288 4096 256 128 4 2 3 1 0 1 > log_dn_$v 2>&1 &
NVFLAGS="$B -DF4_RES=1" bash build.sh o_$v 4096 4096 256 128 4 2 3 1 0 1 > log_o_$v 2>&1 &
NVFLAGS="$B" bash build.sh qkv_$v 4096 6144 256 128 4 2 3 1 0 1 > log_qkv_$v 2>&1 &
NVFLAGS="$B" bash build.sh qkv128_$v 4096 6144 128 128 2 4 4 1 0 1 > log_qkv128_$v 2>&1 &
NVFLAGS="$B -DF4_RES=1" bash build.sh o128_$v 4096 4096 128 128 2 4 4 1 0 1 > log_o128_$v 2>&1 &
NVFLAGS="$B -DF4_RES=1" bash build.sh dn128_$v 12288 4096 128 128 2 4 4 1 0 1 > log_dn128_$v 2>&1 &
wait; for f in gu dn o qkv qkv128 o128 dn128; do echo "$f: $(tr '\n' ' ' < log_${f}_$v)"; done
