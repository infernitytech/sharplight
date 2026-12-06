#!/bin/bash
# usage: build.sh name K N [extra -D flags...]; defaults: F8N_BLOCK_SCALED=1 F8N_WG=1 XCAP=$XCAP or 8192, family arch sm_120f
n=$1; K=$2; N=$3; shift 3
export PATH=$HOME/.local/cuda-13.2/bin:$PATH
# shellcheck disable=SC2068
nice nvcc -O3 -std=c++17 -ccbin g++-15 -gencode arch=compute_120f,code=sm_120f -DSL_FAMILY_ARCH=1 -DK=$K -DN=$N -DY_STRIDE=$N -DXCAP=${XCAP:-8192} \
  -DF8N_BLOCK_SCALED=1 -DF8N_WG=1 $@ -o "$n" main.cu -lcuda -lnvidia-ml -Xptxas -v 2>&1 | grep -E "error|registers|spill|Compiling entry" | head -8
