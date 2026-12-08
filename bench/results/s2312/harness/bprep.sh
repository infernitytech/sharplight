#!/bin/bash
OUT=$1; shift
~/.local/cuda-13.2/bin/nvcc -ccbin /usr/bin/g++-15 -O3 -std=c++17 -gencode arch=compute_120,code=sm_120 -lineinfo -DKERNEL_FILE='"'"$(git rev-parse --show-toplevel)"'/src/Sharplight.Shaders/Kernels/delta_chunk_prep_native.cu"' \
 -DHK=16 -DHV=48 -DDK=128 -DDV=128 -DSCALE=0.088388346f -DMULTI_SEQ=1 -DSNAPSHOT=1 -DSTATE_FMT=0 -DSROWS=2112 -DCHUNK_MIN=64 -DPREP_HPW=3 -DG_TS=48 -DB_TS=48 "$@" hprep.cu -o $OUT -lcuda -Xptxas -v 2>&1 | grep -E "error|registers|spill" | head
