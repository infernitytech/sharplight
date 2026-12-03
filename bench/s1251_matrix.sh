#!/bin/bash
# #1251 context matrix (docs/benchmarks.md section 364): Qwen3.8-27B dense and the 35B-A3B MoE on every backend at several
# context sizes, Sharplight against llama.cpp (same GGUF) and vLLM (same safetensors checkpoint), under one fixed protocol.
#
# usage: s1251_matrix.sh <engine> <name> <model> [extra engine args...]
#   engine: sharplight-cuda | sharplight-vulkan | sharplight-metal | llama-cuda | llama-vulkan | llama-metal | vllm | vllm-metal
#           (vllm = vLLM on CUDA; vllm-metal = the vllm-metal plugin (MLX) on Apple Silicon, venv VLLM_METAL_VENV, #1292)
#   name:   result label, e.g. 27b-q4km, 35b-a3b-q4km, 27b-nvfp4
#
# Protocol (the same for every engine; change it only through the variables below, and for all engines at once):
#   ppN   prefill of N random prompt tokens from an empty cache (tok/s = N / time), at most BATCH rows per forward pass
#         (Sharplight --batch, llama-bench -b/-ub, vLLM max_num_batched_tokens)
#   tgN   64 decode steps after an N-token prompt (depth N), single sequence, greedy
#   All layers on the GPU, flash attention on, f16 KV cache (vLLM: its "auto" cache type), one sequence, no speculation,
#   no prefix cache. Sharplight: mean ± sd of its 5 prefill runs ("per run" line), mean of REPS decode runs, one process
#   per N. llama-bench: mean of REPS repetitions. vLLM: median of REPS.
#   Before each point the GPU state (clocks, memory, other processes) and the host load average go into the log.
#
# env: CTXS ("512 4096 16384 32768"), REPS (3), BATCH (2048), OUT_DIR (bench/results/s1251/<host>),
#      SHARPLIGHT_CLI (default: this checkout's Release build), LLAMA_DIR (folder with runtime.llama-<LLAMA_BUILD>-<backend>/),
#      LLAMA_BUILD (b12948), LLAMA_CUDA (cuda12: the folder suffix of the CUDA build), VLLM_VENV (virtualenv with vLLM),
#      VLLM_GPU_UTIL (0.9), VLLM_METAL_VENV (virtualenv with vllm-metal).
# Summary table: python3 bench/s1251_summarize.py <OUT_DIR>
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ENG=$1; NAME=$2; MP=$3; shift 3; EXTRA=("$@")
# macOS bash 3.2 treats "${EXTRA[@]}" of an empty array as unbound under set -u, hence ${EXTRA[@]+"${EXTRA[@]}"} (#1292).
X="${EXTRA[*]:-}"
HOST=$(hostname -s 2>/dev/null || hostname)
OUT_DIR=${OUT_DIR:-$HERE/results/s1251/$HOST}; mkdir -p "$OUT_DIR"
CTXS=${CTXS:-512 4096 16384 32768}; REPS=${REPS:-3}; BATCH=${BATCH:-2048}

conditions() {
  if command -v nvidia-smi > /dev/null 2>&1; then
    "$HERE/gpu_check.sh"
  fi
  echo "loadavg: $(cat /proc/loadavg 2>/dev/null || sysctl -n vm.loadavg 2>/dev/null)"
}

case $ENG in
  sharplight-*)
    P=${ENG#sharplight-}
    CLI=${SHARPLIGHT_CLI:-$HERE/../samples/Sharplight.Cli/bin/Release/net11.0/sharplight}
    # The apphost finds a dotnetup SDK (Mac mini: ~/Library/Application Support/dotnetup) only through DOTNET_ROOT.
    if [ -z "${DOTNET_ROOT:-}" ] && command -v dotnet > /dev/null 2>&1; then
      DOTNET_ROOT=$(dirname "$(readlink -f "$(command -v dotnet)" 2>/dev/null || command -v dotnet)"); export DOTNET_ROOT
    fi
    OUT=$OUT_DIR/sharplight-${P}_$NAME.txt; : > "$OUT"
    echo "# $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) $CLI --provider $P --batch $BATCH ${X}" >> "$OUT"
    for N in $CTXS; do
      conditions | sed "s/^/[N=$N] # /" >> "$OUT"
      SHARPLIGHT_BENCH_DECODE_RUNS=$REPS "$CLI" "$MP" --provider "$P" --bench "$N" --ctx $((N + 128)) --batch "$BATCH" ${EXTRA[@]+"${EXTRA[@]}"} \
        2> "$OUT_DIR/sharplight-${P}_${NAME}_$N.err" | grep -E '^prefill' | sed "s/^/[N=$N] /" >> "$OUT"
    done ;;
  llama-*)
    B=${ENG#llama-}
    [ "$B" = cuda ] && B=${LLAMA_CUDA:-cuda12}
    L=${LLAMA_DIR:?set LLAMA_DIR}/runtime.llama-${LLAMA_BUILD:-b12948}-$B
    [ -x "$L/llama-bench" ] || L=${LLAMA_DIR}
    OUT=$OUT_DIR/llama-${ENG#llama-}_$NAME.jsonl; : > "$OUT"
    LOG=${OUT%.jsonl}.log; conditions > "$LOG"
    LB=(env LD_LIBRARY_PATH="$L" DYLD_LIBRARY_PATH="$L" "$L/llama-bench" -m "$MP" -ngl 99 -fa 1 -b "$BATCH" -ub "$BATCH" -r "$REPS" -o jsonl)
    for N in $CTXS; do
      conditions | sed "s/^/[N=$N] # /" >> "$LOG"
      "${LB[@]}" -p "$N" -n 0 ${EXTRA[@]+"${EXTRA[@]}"} >> "$OUT" 2>> "$LOG"
      "${LB[@]}" -p 0 -n 64 -d "$N" ${EXTRA[@]+"${EXTRA[@]}"} >> "$OUT" 2>> "$LOG"
    done ;;
  vllm)
    OUT=$OUT_DIR/vllm_$NAME.json
    LOG=${OUT%.json}.log; conditions > "$LOG"
    # FlashInfer (vLLM's default attention / FP4 kernels) JIT-builds with the venv's ninja and nvcc: put both on PATH. Without a
    # system toolkit in /usr/local/cuda (fedora-blackwell), CUDA_HOME falls back to the venv's nvidia/cu13 wheel (nvcc 13.5), else
    # vLLM fails at startup on the NVFP4 checkpoints with "Could not find nvcc" (#1293).
    # That wheel's nvcc (13.5) is newer than its runtime headers (13.0), and it has no libcudart.so link: FlashInfer's JIT then needs
    # CCCL's toolkit check off, a -L folder with that link, and few parallel jobs (cicc runs out of memory at the default).
    if [ -z "${CUDA_HOME:-}" ] && [ ! -x /usr/local/cuda/bin/nvcc ]; then
      for d in "${VLLM_VENV:?set VLLM_VENV}"/lib/python3*/site-packages/nvidia/cu1[0-9]; do
        if [ -x "$d/bin/nvcc" ]; then
          export CUDA_HOME=$d
          LINKS=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1251-cudart; mkdir -p "$LINKS"
          ln -sf "$(ls "$d"/lib/libcudart.so.* | head -1)" "$LINKS/libcudart.so"
          export FLASHINFER_EXTRA_CUDAFLAGS=${FLASHINFER_EXTRA_CUDAFLAGS:--DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK}
          export FLASHINFER_EXTRA_LDFLAGS=${FLASHINFER_EXTRA_LDFLAGS:--L$LINKS} MAX_JOBS=${MAX_JOBS:-4}
        fi
      done
    fi
    PATH="${VLLM_VENV:?set VLLM_VENV}/bin:${CUDA_HOME:-/usr/local/cuda}/bin:$PATH" CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} VLLM_USE_FLASHINFER_SAMPLER=0 "$VLLM_VENV/bin/python" -I "$HERE/s1251_vllm.py" "$MP" "$NAME" \
      --ctxs "$(echo $CTXS | tr ' ' ,)" --reps "$REPS" --batch "$BATCH" --gpu-util "${VLLM_GPU_UTIL:-0.9}" --out "$OUT" ${EXTRA[@]+"${EXTRA[@]}"} \
      >> "$LOG" 2>&1 ;;
  vllm-metal)
    # vllm-metal (vLLM's Apple Silicon plugin on MLX) keeps vLLM's LLM API, so the same driver measures it (#1292).
    OUT=$OUT_DIR/vllm-metal_$NAME.json
    LOG=${OUT%.json}.log; conditions > "$LOG"
    "${VLLM_METAL_VENV:?set VLLM_METAL_VENV}/bin/python" -I "$HERE/s1251_vllm.py" "$MP" "$NAME" --engine vllm-metal \
      --ctxs "$(echo $CTXS | tr ' ' ,)" --reps "$REPS" --batch "$BATCH" --gpu-util "${VLLM_GPU_UTIL:-0.9}" --out "$OUT" ${EXTRA[@]+"${EXTRA[@]}"} \
      >> "$LOG" 2>&1 ;;
  *) echo "unknown engine $ENG"; exit 1 ;;
esac
echo "done $ENG $NAME -> $OUT"
