#!/bin/bash
# Energy split of [17408 -> 5120] at 2,048 rows (128 x 128 tile, one copy warp, as on main before #1340): full kernel; ABL=2 no tensor copies
# and no waits (MMAs on stale stages + fragment loads); ABL_NOMMA no MMAs (copies + fragment loads); both (fragment loads only).
# usage (from harness/): bash abl/ablate.sh > abl/ablate.txt   (applies abl/gemm_fp4_abl.patch to a copy of the kernel)
export PATH=$HOME/.local/cuda-13.2/bin:$PATH
cp ../../../../src/Sharplight.Shaders/Kernels/gemm_fp4_native.cu abl/gemm_fp4_abl.cu && patch -s abl/gemm_fp4_abl.cu abl/gemm_fp4_abl.patch
sed "s#../../../../src/Sharplight.Shaders/Kernels/gemm_fp4_native.cu#gemm_fp4_abl.cu#; s#\"epi.h\"#\"../epi.h\"#" wrap_g.cu > abl/wrap_g_abl.cu
for v in "full -DABL=0" "compute -DABL=2" "copies+loads -DABL_NOMMA=1" "loads -DABL=2 -DABL_NOMMA=1"; do set -- $v
 sed "s#wrap_g.cu#abl/wrap_g_abl.cu#" build.sh | NVFLAGS="-ccbin g++-15 -DF4_TMA=1 -DF4_WP=1 $2 $3" bash -s ab_$1 17408 5120 128 128 2 4 4 1 0 1 | grep -i "error"
 for r in 1 2; do echo "$1: $(SUSN=3000 NOCHECK=1 ./ab_$1 2048 5 | tail -1)"; done; done
