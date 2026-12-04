#!/bin/bash
# harness.sh: attn_decode_native.cu alone (bench/s78_decode/bench_decode.cu, paged f16 cache) at Llama-3.2-1B's shape (HQ 32 / HKV 8,
# D 64, 4 heads per block) or, with QWEN=1, Qwen3-0.6B's (HQ 16 / HKV 8, D 128, 2 heads per block): T rows x L keys with S key ranges
# per row (DEC_TARGET_WG = T x 8 x S; ARCH=sm_89 for an RTX 4090, NVCCFLAGS e.g. -allow-unsupported-compiler). Prints the kernel time and the cache read rate per point (benchmarks.md §307).
cd "$(dirname "$0")/../../s78_decode" || exit 1
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
TMP=$(mktemp -d)
if [ -n "$QWEN" ]; then SHAPE="-DHQ=16 -DHKV=8 -DD=128 -DHPW=2"; else SHAPE="-DHQ=32 -DHKV=8 -DD=64 -DHPW=4"; fi
for L in ${KEYS:-1024 4096 16384}; do for T in ${ROWS:-8 12 16 20 32 48 64}; do for S in ${SPLITS:-1 2 4 8}; do
  "$NVCC" $NVCCFLAGS -O3 -arch=${ARCH:-sm_120} -std=c++17 -DT_ROWS=$T -DL_KEYS=$L $SHAPE -DPAGED=1 -DDEC_TARGET_WG=$((T * 8 * S)) \
    -DKFILE='"../../src/Sharplight.Shaders/Kernels/attn_decode_native.cu"' bench_decode.cu -o "$TMP/d" 2>/dev/null && "$TMP/d"
done; done; done
rm -rf "$TMP"
