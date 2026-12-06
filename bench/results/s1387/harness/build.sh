#!/bin/bash
# usage: build.sh name K N [extra -D flags...]; defaults: MQN_FMT=61 (Q4Z_G32) raw ring, 128-row tiles, sm_120
n=$1; K=$2; N=$3; shift 3
export PATH=$HOME/.local/cuda-13.2/bin:$PATH
# shellcheck disable=SC2068
nice nvcc -O3 -std=c++17 -ccbin g++-15 -gencode arch=compute_120,code=sm_120 -DK=$K -DN=$N -DY_STRIDE=$N -DROW_BYTES=$((K/32*20))ull \
  -DMQN_FMT=61 -DMQN_BM=128 -DMQN_SKIP=0 -DMQN_RAW=1 $@ -o "$n" main.cu -lcuda -lnvidia-ml -Xptxas -v 2>&1 | grep -E "error|registers|spill" | head -8
