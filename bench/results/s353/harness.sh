#!/bin/bash
# Harness sweep of #353 (benchmarks §192): q / k / v [4096 → 4096 + 1024 + 1024] of Qwen3-8B on the RTX 4090, separate launches (own splits)
# against the MQN_MULTI form (q its own split, k / v clamp(SMs / their tiles, 1, 4), as NativeMmqSplitOf) and the q + k pair.
# usage: bench/results/s353/harness.sh [MQN_FMT]   (L2 flushed before each launch)
# env: CUDA_BIN (folder holding nvcc), HOST_CXX (a host compiler nvcc accepts, e.g. g++-15 for CUDA 13.3).
[ -n "$CUDA_BIN" ] && export PATH=$CUDA_BIN:$PATH; CXX_HOST=${HOST_CXX:-g++}
cd "$(dirname "$0")/../../s216_mmq"
F=${1:-4}; SMS=128; K=4096
run() { nvcc -ccbin $CXX_HOST -O3 -gencode arch=compute_89,code=sm_89 -std=c++17 -DK=$K -DREPS=30 -DNOREF=1 -DMQN_FMT=$F "$@" -DKFILE='"../../src/Sharplight.Shaders/Kernels/gemm_mmq_native.cu"' bench_mmq.cu -o /tmp/b353s 2>&1 | grep -i error; /tmp/b353s | grep FMT | sed 's/.*: \([0-9.]*\) us.*/\1/'; }
own() { local tiles=$1; local s=1; if (( tiles * 2 <= SMS )); then s=$(( SMS / tiles )); (( s > 4 )) && s=4; fi; echo $s; }
for T in 128 256 384 512 768 1024 1536 2048; do
  if (( T <= 64 )); then BM=64; else BM=128; fi
  tt=$(( (T + BM - 1) / BM ))
  sq=$(own $(( 32 * tt ))); sk=$(own $(( 8 * tt )))
  rest=$(( 16 * tt )); r=$(( SMS / rest )); (( r < 1 )) && r=1; (( r > 4 )) && r=4
  q=$(run -DTT=$T -DN=4096 -DMQN_SPLIT=$sq); k=$(run -DTT=$T -DN=1024 -DMQN_SPLIT=$sk)
  mx=$(( sq > r ? sq : r ))
  m=$(run -DTT=$T -DMQN_MULTI=3 -DMULTI_O1=4096 -DMULTI_O2=5120 -DMQN_S0=$sq -DMQN_S1=$r -DMQN_S2=$r -DMQN_SPLIT=$mx -DN=6144)
  mo=$(run -DTT=$T -DMQN_MULTI=3 -DMULTI_O1=4096 -DMULTI_O2=5120 -DMQN_S0=$sq -DMQN_S1=$sk -DMQN_S2=$sk -DMQN_SPLIT=$(( sq > sk ? sq : sk )) -DN=6144)
  # q + k only (v of another format): rest = 8 tt
  r2=$(( SMS / (8 * tt) )); (( r2 < 1 )) && r2=1; (( r2 > 4 )) && r2=4
  m2=$(run -DTT=$T -DMQN_MULTI=2 -DMULTI_O1=4096 -DMQN_S0=$sq -DMQN_S1=$r2 -DMQN_SPLIT=$(( sq > r2 ? sq : r2 )) -DN=5120)
  echo "T $T  q(s$sq) $q  k/v(s$sk) $k  sep $(echo "$q + 2*$k" | bc)  multi(own) $mo  multi(rule s$r) $m  | q+k sep $(echo "$q + $k" | bc) multi2(s$r2) $m2"
done
