#!/bin/bash
# Isolated FP4 GEMM of docs/benchmarks.md section 343 (#1125): the four Qwen3-8B prompt shapes at 2,048 rows, per-thread cp.async copies
# against the tensor-copy form (F4_TMA: four stages of 128 values of K). Replace <tree> in wrap_*.cu with the repository root first; needs
# nvcc (CUDA 12.8+) and -lcuda (on a host whose gcc nvcc rejects, NVFLAGS="-ccbin g++-15"). Output: "sustained" = mean of 400
# back-to-back launches, "best" = min of 5 after a 256 MB L2 flush. Without NOCHECK=1 the first 64 rows are checked against a CPU
# reference (STRIDET=s checks rows 0, s, 2s, ...). The #1106 form for comparison: bench/results/s1106/harness on that commit.
cd "$(dirname "$0")" || exit 1; export NOCHECK=1; BASE=$NVFLAGS
run() { NVFLAGS="$BASE $1" bash build.sh g "$2" "$3" 128 128 2 4 "$5" 1 "$4" 1 | grep -i error; echo -n "[$1 K=$2 N=$3 dual=$4] "; ./g 2048 5 | tail -1; }
for s in "4096 12288 1" "12288 4096 0" "4096 6144 0" "4096 4096 0"; do set -- $s; run "" "$1" "$2" "$3" 2; run "-DF4_TMA=1" "$1" "$2" "$3" 4; done
