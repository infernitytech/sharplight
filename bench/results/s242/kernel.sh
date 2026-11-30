#!/usr/bin/env bash
# Plain (0) and tail-split (1) attn_prefill_native on the standalone harness, ms per pass (minimum of 3 processes of 100 launches).
# Usage: bench/results/s242/kernel.sh <SMs> [heads-rows ...]   (from the repo root; NVCC, CCBIN override the compiler)
# EX="-DFN_TAIL_EX=..." passes extra macros to the tail build.
set -e
sms=$1; shift; shapes=${@:-32-2048 24-2048 40-2048 48-2048 64-2048 24-2560 32-3072 32-3584 40-3584 48-3584 32-4096 16-8192}
here=$PWD; tmp=$(mktemp -d); cd bench/s58_attn
for s in $shapes; do for d in 128 256; do
  st=3; bc=64; [ $d -gt 128 ] && st=2 bc=32
  for t in 0 1; do
    ${NVCC:-nvcc} -ccbin ${CCBIN:-g++-15} -O3 -arch=sm_120 -std=c++17 -DHQ=${s%-*} -DTQ=${s#*-} -DHKV=8 -DD=$d -DDV=$d -DWINDOW=0 -DHAS_SINKS=0 \
      -DFN_WARPS=8 -DFN_MR=1 -DFN_STAGES=$st -DFN_BC=$bc -DREPS=100 -DFN_SLOTS=$sms -DFN_TAIL=$t ${EX:-} \
      -DKFILE='"../../src/Sharplight.Shaders/Kernels/attn_prefill_native.cu"' bench_attn.cu -o $tmp/b${d}_$t-$s &
  done; wait
  echo "== d$d heads-rows $s"; (cd $tmp && python3 -I $here/bench/results/s242/sweep.py $d 0-$s,1-$s 0,2048,6144,14336)
done; done
rm -rf $tmp
