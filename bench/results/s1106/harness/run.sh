#!/bin/bash
# Isolated FP4 GEMM of docs/benchmarks.md section 336 (#1106): the four Qwen3-8B prompt shapes at 2,048 rows, per-thread cp.async copies
# against the tensor-copy form (F4_TMA). Replace <tree> in wrap_*.cu with the repository root first; needs nvcc (CUDA 12.8+) and -lcuda.
# Output: "sustained" = mean of 400 back-to-back launches, "best" = min of 5 after a 256 MB L2 flush.
cd "$(dirname "$0")"; export NOCHECK=1
run() { sed -i "s#^nice nvcc -O3 .*-gencode#nice nvcc -O3 $1 -gencode#" build.sh; bash build.sh g $2 $3 128 128 2 4 2 1 $4 1 | grep -i error; echo -n "[$1 K=$2 N=$3 dual=$4] "; ./g 2048 5 | tail -1; }
for s in "4096 12288 1" "12288 4096 0" "4096 6144 0" "4096 4096 0"; do set -- $s; run "" $1 $2 $3; run "-DF4_TMA=1" $1 $2 $3; done
sed -i "s#^nice nvcc -O3 .*-gencode#nice nvcc -O3 -gencode#" build.sh
