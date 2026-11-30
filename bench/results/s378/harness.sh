#!/bin/bash
# harness.sh [out dir]: §189's harness (bench/results/s189/harness.sh) for #378: builds bench/s216_mmq/bench_mmq.cu per variant on a few
# shapes and A/Bs them interleaved (3 runs each, minimum µs and minimum SM cycles per block; the cycle count does not move with the
# boost clock, the µs do by up to ~7 % on a shared host). NVCC: CUDA 13 nvcc (fedora-ws: ~/.infernity/vendor/toolchain/cuda-13.3.1,
# with CCBIN=g++-15). EXTRA: more nvcc flags (default "-DMQN_FMT=6"); VARIANTS: "tag:flags;..." (default staged MQN_RAW=0 vs the raw
# ring). A variant's flags may start with "@<kernel file>" to build another copy of gemm_mmq_native.cu (e.g. main's, for Q8_0R).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; OUT=${1:-/tmp/s378}; mkdir -p "$OUT"
NV=${NVCC:-~/.infernity/vendor/toolchain/cuda-13.3.1/bin/nvcc}
CCB=${CCBIN:+-ccbin $CCBIN}
cd "$HERE/../../s216_mmq"
VARIANTS=${VARIANTS:-"staged:-DMQN_RAW=0;raw:"}
SHAPES=${SHAPES:-"-DK=12288 -DN=4096 -DTT=2048|-DK=12288 -DN=4096 -DTT=512|-DK=4096 -DN=12288 -DTT=2048|-DK=4096 -DN=4096 -DTT=512|-DK=4096 -DN=12288 -DTT=2048 -DMQN_DUAL=1 -DMQN_Y8=1"}
IFS='|' read -ra shapes <<< "$SHAPES"; IFS=';' read -ra vars <<< "$VARIANTS"
for sh in "${shapes[@]}"; do
  tags=()
  for v in "${vars[@]}"; do
    tag=${v%%:*}; flags=${v#*:}; tags+=("$tag")
    kfile=../../src/Sharplight.Shaders/Kernels/gemm_mmq_native.cu
    if [[ $flags == @* ]]; then kfile=${flags%% *}; kfile=${kfile#@}; flags=${flags#"@$kfile"}; fi
    # shellcheck disable=SC2086
    $NV $CCB -allow-unsupported-compiler -O3 -gencode arch=compute_89,code=sm_89 -std=c++17 ${EXTRA:--DMQN_FMT=6} $sh $flags -DNOREF=1 \
      -DKFILE="\"$kfile\"" bench_mmq.cu -o "$OUT/b_$tag" 2>&1 | grep -E "error" || true
  done
  echo "== $sh"
  for r in 1 2 3; do for t in "${tags[@]}"; do "$OUT/b_$t" | awk -v t="$t" '/^regs/{g=$2} / us /{for(i=1;i<=NF;i++) if($i=="us") u=$(i-1)} /cycles per block/{c=$4} END{print t, g, u, c}'; done; done \
    | awk '{g[$1]=$2; if(!($1 in u)||$3<u[$1])u[$1]=$3; if(!($1 in c)||$4<c[$1])c[$1]=$4} END{for(k in u) printf "%-8s regs %3d  %8.1f us  %9d cycles/block\n", k, g[k], u[k], c[k]}' | sort
done
