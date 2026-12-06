#!/bin/bash
# #1962 kernel-only table: our attn_prefill_native (f8e4m3 cache, step form) vs FlashInfer's paged FP8-KV prefill, min of 20 cold-L2
# launches and the mean of 30 back-to-back ones, 8,192 x 8,192 and 2,048 rows over 0 / 2K / 8K / 16K / 30K cached keys.
set -e
H="$(cd "$(dirname "$0")" && pwd)"; W=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/1962; mkdir -p "$W"
TQ=8192 "$H/mk.sh" "$W/a8k"; TQ=2048 NPAST=30720 "$H/mk.sh" "$W/a2k"
NOREF=1 SUS=30 "$W/a8k"
for p in 0 2048 8192 16384 30720; do PAST=$p NOREF=1 SUS=30 "$W/a2k"; done
# FlashInfer JIT with the venv's nvcc 13.5 (as bench/s1251_matrix.sh sets it up)
d=$HOME/.venvs/vllm/lib/python3.12/site-packages/nvidia/cu13; export CUDA_HOME=$d
L=$W/cudart; mkdir -p $L; ln -sf "$(ls $d/lib/libcudart.so.* | head -1)" $L/libcudart.so
export FLASHINFER_EXTRA_CUDAFLAGS=-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK FLASHINFER_EXTRA_LDFLAGS=-L$L MAX_JOBS=4 PATH=$HOME/.venvs/vllm/bin:$d/bin:$PATH
SUS=30 "$HOME/.venvs/vllm/bin/python" -I "$H/fi_f8.py" 8192
for p in 0 2048 8192 16384 30720; do SUS=30 "$HOME/.venvs/vllm/bin/python" -I "$H/fi_f8.py" 2048 $p; done
