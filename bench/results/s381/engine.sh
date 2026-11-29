#!/bin/bash
# Benchmarks §195.3.1 (#381): the window-pool runs of s375/engine.sh (8 slots x 8K, window pool for 2 / 1 slots' windows, 8 concurrent
# greedy chats through the engine) after admission counts each sequence's window blocks at MaxTokens. Compare the ids with the s375
# references (python3 ../s375/compare.py). The caller pins one GPU. env PROV (cuda|vulkan), DEPTH, GEN, BATCH (as s375/engine.sh).
# usage: engine.sh <gemma-4-31B-it-Q4_K_M.gguf> [out dir]
HERE="$(cd "$(dirname "$0")" && pwd)"; G=${1:?gemma gguf}; OUT=${2:-$HERE}; PROV=${PROV:-cuda}; D=${DEPTH:-1536}; N=${GEN:-256}; B=${BATCH:-512}
BB=$HERE/../../BatchBench/bin/Release/net11.0/BatchBench
run() {   # name, BatchBench args...
  local name=$1; shift
  timeout 3600 "$BB" "$G" --provider "$PROV" --depth $D --batch $B --engine 8 --gen $N --engine-out "$OUT/$name.ids" --log "$@" 2>&1 \
    | grep -E 'EstimateFootprint|decoder needs|Compiled|decoder:|engine:|error|rror|xception' > "$OUT/$name.txt"
}
run engine_d${D}_g${N}_ws2_concurrent_$PROV --slots 8 --ctx 8192 --window-slots 2
run engine_d${D}_g${N}_ws1_concurrent_$PROV --slots 8 --ctx 8192 --window-slots 1
