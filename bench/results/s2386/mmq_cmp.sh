#!/bin/bash
# #2386: mmq_cmp.sh "cfg1" ... : bench/s216_mmq/bench_mmq.cu (ZINT, raw ring) per macro set on sm_89 (ARCH=120 for Blackwell), compiled in
# parallel, run RUNS (2) times round-robin; prints sustained us (LAYERS weight copies back to back), the check and the output hash.
# FMT (default -DMQN_FMT=161) is the default format; a config may override it with its own -DMQN_FMT=. e.g.
#   mmq_cmp.sh "-DK=4096 -DN=12288 -DTT=64 -DMQN_BM=64 -DMQN_DUAL=1 -DMQN_WPAIR=2 -DMQN_RWN=4 -DMQN_WBLK=0" "... -DMQN_RWN=4" (windows vs block slots)
export PATH=${CUDA_BIN:-/usr/local/cuda/bin}:$PATH
ROOT=${ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}
KF=${KFILE:-$ROOT/src/Sharplight.Shaders/Kernels/gemm_mmq_native.cu}
i=0; B=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s2386/mmqbin; mkdir -p $B
for c in "$@"; do i=$((i+1)); f=${FMT:--DMQN_FMT=161}; [[ "$c" == *MQN_FMT=* ]] && f=; nvcc -ccbin g++-15 -O3 -gencode arch=compute_${ARCH:-89},code=sm_${ARCH:-89} -std=c++17 -DMQN_ZINT=1 -DMQN_RAW=1 -DREPS=${REPS:-50} -DLAYERS=${LAYERS:-6} $f $c -DKFILE="\"$KF\"" $ROOT/bench/s216_mmq/bench_mmq.cu -o $B/b$i 2>&1 | grep -i " error" & done; wait
for r in $(seq ${RUNS:-2}); do i=0; for c in "$@"; do i=$((i+1)); echo "[$c] $($B/b$i | grep -E "sustained|FMT|check|hash|smem" | sed -E 's/check: relative rms ([^,]*),.* (OK|FAIL)/check \1 \2/; s/regs ([0-9]+) local ([0-9]+) smem ([0-9]+).*/regs \1 smem \3/; s/\(6 weight copies back to back\)//; s/kcycles per K step/kc\/step/' | tr '\n' ' ')"; done; done
