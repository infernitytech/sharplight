#!/bin/bash
# #2909: builds the tile A/B binaries of tiles.sh into fp4/ and fp8/ from #1899's harnesses (bench/results/s1899, copied here so the
# kernels' relative include paths hold): the engine's forms of the Qwen3.8-27B-NVFP4 prompt GEMMs at a ~1K-row step, each on the 256-row
# tile (_w, what the engine runs at 1,016-1,024 rows except q / k / v) and the 128-row tile (_n). XCAP 1152 = BatchBench --batch 1152.
set -e; cd "$(dirname "$0")"; mkdir -p fp4 fp8
cp ../s1899/fp8/{main.cu,epi.h,build.sh,cap.sh} fp8/; cp ../s1899/fp4/{main.cu,wrap_g.cu,wrap_q.cu,epi.h,build.sh,cap.sh} fp4/
export CUDA_HOME=${CUDA_HOME:-$HOME/.local/cuda-13.2}; export PATH=$CUDA_HOME/bin:$PATH XCAP=1152
(cd fp8
 bash build.sh qkv_w 5120 14336 -DMULTI=3 -DMULTI_O1=12288 -DMULTI_O2=13312 -DF8N_WIDE=1 & bash build.sh qkv_n 5120 14336 -DMULTI=3 -DMULTI_O1=12288 -DMULTI_O2=13312 &
 bash build.sh in_w 5120 16384 -DMULTI=2 -DMULTI_O1=10240 -DY16_MIN=0 -DY16_MIN_1=1 -DF8N_WIDE=1 & bash build.sh in_n 5120 16384 -DMULTI=2 -DMULTI_O1=10240 -DY16_MIN=0 -DY16_MIN_1=1 &
 bash build.sh o_w 6144 5120 -DF8N_RES=1 -DF8N_WIDE=1 & bash build.sh o_n 6144 5120 -DF8N_RES=1 & wait)
(cd fp4; B="-ccbin g++-15 -DF4_TMA=1 -DF4_WP=1 -DF4_WG=1"
 NVFLAGS="$B -DF4_QOUT=1" bash build.sh gu_w 5120 17408 256 128 2 4 3 1 1 1 & NVFLAGS="$B -DF4_QOUT=1" bash build.sh gu_n 5120 17408 128 128 2 4 4 1 1 1 &
 NVFLAGS="$B" bash build.sh dn_w 17408 5120 256 128 4 2 3 1 0 1 & NVFLAGS="$B" bash build.sh dn_n 17408 5120 128 128 2 4 4 1 0 1 & wait)
(cd micro; nvcc -O3 -ccbin g++-15 -std=c++17 -gencode arch=compute_120f,code=sm_120f -o mc mc.cu -lnvidia-ml 2>&1 | grep -v Advisory || true
 nvcc -O3 -ccbin g++-15 -std=c++17 -gencode arch=compute_120f,code=sm_120f -o rd rd.cu -lnvidia-ml)
