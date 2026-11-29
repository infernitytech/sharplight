#!/bin/bash
# Benchmarks §195 (#375): Gemma 4 31B Q4_K_M on 8 slots x 8K with the window-sized KV pool for all / 2 / 1 slots' windows (#366,
# BatchBench --window-slots). Two pool settings: a fixed paged pool (KV=32768 tokens, so the memory difference is the window pool alone) and
# the default pool the decoder fit shrinks to the device (KV=default: the window pool's savings become main-pool tokens). BatchBench steps the
# decoder without the engine, so --sizes stays <= the window slots for sequences longer than a window (DEPTH 4096 > the 1024-key window).
# Memory is the process's own (nvidia-smi -q -d PIDS for the run's pid, sampled every 0.5 s). The caller pins one GPU (CUDA_VISIBLE_DEVICES,
# SHARPLIGHT_VK_DEVICES). env PROV (cuda|vulkan), SLOTS (default 8), CTX (default 8192), BATCH (rows per step, default 2048), DEPTH, KVS ("32768 default").
# usage: run.sh <gemma-4-31B-it-Q4_K_M.gguf> [out dir]
HERE="$(cd "$(dirname "$0")" && pwd)"; G=${1:?gemma gguf}; OUT=${2:-$HERE}; PROV=${PROV:-cuda}; BATCH=${BATCH:-2048}; D=${DEPTH:-4096}; S=${SLOTS:-8}; C=${CTX:-8192}
BB=$HERE/../../BatchBench/bin/Release/net11.0/BatchBench
peak() {   # runs "$@" and writes its output and its own peak device memory to $OUT/$name.txt
  local name=$1; shift
  "$@" > "$OUT/.log" 2>&1 & local pid=$!
  local max=0
  while kill -0 $pid 2>/dev/null; do
    for c in $(pgrep -P $pid) $pid; do
      m=$(nvidia-smi -q -d PIDS | awk -v p=$c '/Process ID/ {cur=$NF} /Used GPU Memory/ && cur==p {print $(NF-1); exit}')
      [ -n "$m" ] && [ "$m" -gt "$max" ] && max=$m
    done
    sleep 0.5
  done
  grep -E 'EstimateFootprint|decoder needs|Compiled|decoder:|^\| [0-9]|rror|xception|weights\+state' "$OUT/.log" > "$OUT/$name.txt"
  echo "process peak MiB: $max" >> "$OUT/$name.txt"; rm -f "$OUT/.log"
}
for KV in ${KVS:-32768 default}; do
  for WS in all 2 1; do
    args=(); [ "$KV" != default ] && args+=(--kv-tokens "$KV"); [ "$WS" != all ] && args+=(--window-slots "$WS")
    SIZES=1,2; [ "$WS" = 1 ] && SIZES=1
    peak "sl_gemma4-31b_s${S}_c$((C / 1024))k_kv${KV}_ws${WS}_b${BATCH}_$PROV" timeout 1800 "$BB" "$G" --provider "$PROV" --slots $S --ctx $C --depth $D \
      --batch $BATCH --sizes $SIZES --modes greedy --reps 20 --feedback --log "${args[@]}"
  done
done
