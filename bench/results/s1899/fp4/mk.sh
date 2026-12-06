#!/bin/bash
# #1899: mk.sh variant "extra flags" — the Qwen3.8-27B-NVFP4 MLP GEMMs as the engine launches them above 256 rows (2,048 / 8,192 rows:
# NativeFp4WideTile): dual gate / up [5120 -> 17408] x 2 with the FP4 row store (F4_QOUT; 256 x 128, 2 x 4 warps, 3 stages, F4_WG) and
# down [17408 -> 5120] (256 x 128, 4 x 2 warps, 3 stages, F4_WG). Planar NVFP4_GS. Patched kernel: -DKERN=\"kern.cu\".
export CUDA_HOME=${CUDA_HOME:-$HOME/.local/cuda-13.2}; export PATH=$CUDA_HOME/bin:$PATH
v=$1; X=$2; B="-ccbin g++-15 -DF4_TMA=1 -DF4_WP=1 -DF4_WG=1 $X"
NVFLAGS="$B -DF4_QOUT=1" bash build.sh gu_$v 5120 17408 256 128 2 4 3 1 1 1 > log_gu_$v 2>&1 &
NVFLAGS="$B" bash build.sh dn_$v 17408 5120 256 128 4 2 3 1 0 1 > log_dn_$v 2>&1 &
wait; cat log_gu_$v log_dn_$v | grep -E "error|spill" | sort | uniq -c
