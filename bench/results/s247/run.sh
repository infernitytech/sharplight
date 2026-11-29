#!/bin/bash
# Benchmarks §190 (#247): Gemma 4 31B Q4_K_M at a 32K depth, one sequence, on the two-slot decoder §154 measured (SLOTS=2) and the one-slot
# multi-sequence decoder BatchBench now builds for --slots 1, both at fixed rows per step (--batch, default 512), and llama-bench. Memory
# is the process's own (nvidia-smi -q -d PIDS for the run's pid, sampled every 0.5 s; Vulkan clients are graphics processes there): whole-card readings move with other
# processes on a shared GPU (Vulkan clients see every GPU). The caller pins one GPU (CUDA_VISIBLE_DEVICES, SHARPLIGHT_VK_DEVICES, which
# also sets GGML_VK_VISIBLE_DEVICES); env LLAMA_ROOT, PROV (cuda|vulkan), WHICH (both|sharplight|llama), BATCH.
# usage: run.sh <gemma-4-31B-it-Q4_K_M.gguf> [out dir]
HERE="$(cd "$(dirname "$0")" && pwd)"; G=${1:?gemma gguf}; OUT=${2:-$HERE}; PROV=${PROV:-cuda}; WHICH=${WHICH:-both}; BATCH=${BATCH:-512}
export GGML_VK_VISIBLE_DEVICES=${SHARPLIGHT_VK_DEVICES:-0}
BB=$HERE/../../BatchBench/bin/Release/net11.0/BatchBench
case $PROV in cuda) LDIR=$LLAMA_ROOT/runtime.llama-b11177-${LLAMA_CUDA_BUILD:-cuda12} ;; vulkan) LDIR=$LLAMA_ROOT/runtime.llama-b11177-vulkan ;; esac
peak() {   # runs "$@" and appends its output and its own peak device memory to $OUT/$name.txt
  local name=$1; shift
  case $WHICH:$name in sharplight:llama_*|llama:sl_*) return ;; esac
  "$@" > "$OUT/.log" 2>&1 & local pid=$!
  local max=0
  while kill -0 $pid 2>/dev/null; do
    for c in $(pgrep -P $pid) $pid; do
      m=$(nvidia-smi -q -d PIDS | awk -v p=$c '/Process ID/ {cur=$NF} /Used GPU Memory/ && cur==p {print $(NF-1); exit}')
      [ -n "$m" ] && [ "$m" -gt "$max" ] && max=$m
    done
    sleep 0.5
  done
  grep -E 'decoder needs|decoder:|^\| [0-9]|^\|[ ]+[0-9]|tg|rror|xception|fit' "$OUT/.log" > "$OUT/$name.txt"
  echo "process peak MiB: $max" >> "$OUT/$name.txt"; rm -f "$OUT/.log"
}
D=${DEPTH:-32768}
for S in 2 1; do
  peak "sl_gemma4-31b_d$((D / 1024))k_s${S}_b${BATCH}_$PROV" timeout 1800 "$BB" "$G" --provider "$PROV" --slots $S --ctx $((D + 512)) --kv-tokens $((D + 1024)) --depth $D \
    --batch $BATCH --sizes 1 --modes greedy --reps 20 --feedback --log
done
peak "llama_gemma4-31b_d$((D / 1024))k_$PROV" env LD_LIBRARY_PATH="$LDIR" timeout 1800 "$LDIR/llama-bench" -m "$G" -ngl 99 -fa 1 -p 0 -n 64 -d $D -r 2
