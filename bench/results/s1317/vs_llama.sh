#!/bin/zsh
# #1317: Gemma 4 E4B prefill, Sharplight Metal (bench/results/s1310/ctx.sh protocol) against llama.cpp b12774 Metal (llama-bench -fa 1 -b/-ub 2048,
# mean of 3), interleaved per N so both see the same machine load. usage: bench/results/s1317/vs_llama.sh <model.gguf> ["512 4096 16384 32768"]
# Q8_0 on the 16 GB Mac mini: SHARPLIGHT_MTL_PREFAULT_LOCK=0. SHARPLIGHT_PRUNE_ROWS=0 measures the graph without row pruning.
cd "${SHARPLIGHT_REPO:-$(git rev-parse --show-toplevel)}"
L=${LLAMA_DIR:-$HOME/src/llama.cpp-b12774/build/bin}
for N in ${=2:-512 4096 16384 32768}; do
  bench/results/s1310/ctx.sh sharplight "$1" $N
  echo -n "llama.cpp N=$N "
  "$L/llama-bench" -m "$1" -ngl 99 -fa 1 -b 2048 -ub 2048 -p $N -n 0 -r 3 -o csv 2>/dev/null | tail -1 | awk -F, '{gsub(/"/,""); print "pp " $(NF-1) " tok/s (sd " $NF ")"}'
done
