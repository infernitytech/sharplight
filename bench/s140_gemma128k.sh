#!/bin/bash
# Gemma 4 31B Q4_K_M at 128K on the session path against llama.cpp b11177, same statistic (docs/benchmarks.md section 140):
# decode after a 128K prompt, mean ± sd of DECODE_RUNS 64-step runs on both sides (Sharplight: `--bench 131072`, each run prefills untimed
# first; llama.cpp: llama-bench tg64 at -d 131072, -r DECODE_RUNS), both engines one after the other in the same GPU hold.
# usage: s140_gemma128k.sh <out dir> <gguf> [sharplight|llama|both]
# env: DECODE_RUNS (3), KV (f16; q8_0 adds --kv-type / -ctk -ctv), LLAMA_ROOT, LLAMA_CUDA_BUILD (cuda12: runtime.llama-b11177-cuda12), SL_ARGS.
HERE="$(cd "$(dirname "$0")" && pwd)"; OUT=${1:?out dir}; MODEL=${2:?gguf}; WHICH=${3:-both}
mkdir -p "$OUT"
RUNS=${DECODE_RUNS:-3}; KV=${KV:-f16}
CLI=$HERE/../samples/Sharplight.Cli/bin/Release/net11.0/sharplight
LDIR=${LLAMA_ROOT:?LLAMA_ROOT}/runtime.llama-b11177-${LLAMA_CUDA_BUILD:-cuda13}
SLKV=(); LKV=()
if [ "$KV" != f16 ]; then SLKV=(--kv-type "$KV"); LKV=(-ctk "$KV" -ctv "$KV"); fi
"$HERE/gpu_check.sh" >> "$OUT/gpu.txt" 2>&1
if [ "$WHICH" != llama ]; then
  # shellcheck disable=SC2086
  SHARPLIGHT_BENCH_PREFILL_REPEATS=0 SHARPLIGHT_BENCH_DECODE_RUNS=$RUNS "$CLI" "$MODEL" --provider cuda --bench 131072 --ctx 131328 \
    "${SLKV[@]}" $SL_ARGS > "$OUT/sl_128k_$KV.txt" 2>&1
fi
if [ "$WHICH" != sharplight ]; then
  LD_LIBRARY_PATH=$LDIR "$LDIR/llama-bench" -m "$MODEL" -ngl 99 -fa 1 "${LKV[@]}" -p 0 -n 64 -d 131072 -r "$RUNS" > "$OUT/llama_128k_$KV.txt" 2>&1
fi
