#!/bin/bash
# Builds and runs bench_sustained.cu, variants interleaved over ROUNDS (docs/benchmarks.md section 270).
# usage: run.sh "<name>|<flags>" ...   env: ROUNDS (3), SM (120), NVCC, CCBIN, OUT_DIR (build dir, default a temp dir)
HERE="$(cd "$(dirname "$0")" && pwd)"; NVCC=${NVCC:-$HOME/.local/cuda-13.2/bin/nvcc}; D=${OUT_DIR:-$(mktemp -d)}
K0=$HERE/../../src/Sharplight.Shaders/Kernels/gemm_f16_native.cu
names=()
for v in "$@"; do
  n=${v%%|*}; f=${v#*|}; names+=("$n")
  case "$f" in *KFILE*) ;; *) f="$f -DKFILE=\"$K0\"" ;; esac
  # shellcheck disable=SC2086
  $NVCC -ccbin "${CCBIN:-g++-15}" -O3 -arch=sm_"${SM:-120}" -std=c++17 $f "$HERE/bench_sustained.cu" -o "$D/$n" -lcuda -lnvidia-ml -lcublasLt -L"$(dirname "$NVCC")/../lib" -Xlinker -rpath -Xlinker "$(dirname "$NVCC")/../lib" || exit 1
done
for r in $(seq "${ROUNDS:-3}"); do for n in "${names[@]}"; do "$D/$n" 1 "$n"; done; done
