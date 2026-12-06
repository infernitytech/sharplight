#!/bin/bash
# #1962: builds bench/s58_attn/bench_attn.cu at Qwen3-8B's attention shapes (32 q / 8 kv heads, head size 128), the form a single
# prompt runs in a serving step (MS=1: paged multi-sequence run), with the lowering's macros for an f8e4m3 cache plus FN_Q16 / FN_F4OUT.
# usage: TQ=<rows> [NPAST=<max depth>] mk.sh <out> [extra nvcc flags]   (then PAST=<depth> NOREF=1 SUS=30 ./<out>)
# nvcc: NVCC (default: the vLLM venv's nvidia/cu13 wheel, 13.5; fedora-blackwell has no system toolkit).
set -e
NV=${NV:-$HOME/.venvs/vllm/lib/python3.12/site-packages/nvidia/cu13}
NVCC=${NVCC:-$NV/bin/nvcc}
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
out=$1; shift
$NVCC -O3 -gencode arch=compute_120f,code=sm_120f -std=c++17 -I"$NV/include" -L"$NV/lib" -Xlinker -rpath="$NV/lib" \
  -DHQ=32 -DHKV=8 -DD=128 -DDV=128 -DTQ=${TQ:-8192} -DNPAST=${NPAST:-0} -DWINDOW=0 -DHAS_SINKS=0 \
  -DFN_WARPS=${W:-8} -DFN_MR=${MR:-1} -DFN_BC=64 -DFN_STAGES=${ST:-3} -DMS=1 -DFN_KVF8=2 -DFN_F8REG=1 -DFN_Q16=1 -DFN_F4OUT=1 -DSL_FAMILY_ARCH=1 \
  "$@" -DKFILE="\"$ROOT/src/Sharplight.Shaders/Kernels/attn_prefill_native.cu\"" "$ROOT/bench/s58_attn/bench_attn.cu" -o "$out"
