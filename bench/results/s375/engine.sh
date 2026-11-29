#!/bin/bash
# Benchmarks §195 (#375), engine path: 8 greedy chats of DEPTH text tokens (default 1536, longer than the 1024-key window) + GEN generated
# (default 256) through the serving engine (BatchBench --engine) on 8 slots x 8K with the window pool for 2 / 1 slots' windows, concurrent
# and serial, and the references: the default window pool on 2 slots (serial) and full-length caches for every layer (window_kv disabled,
# 2 slots x 2K, serial). Each run writes its generated ids (<name>.ids, one line per chat); compare.py compares them with the references.
# The caller pins one GPU. env PROV (cuda|vulkan), DEPTH, GEN, BATCH (rows per step, default 512).
# usage: engine.sh <gemma-4-31B-it-Q4_K_M.gguf> [out dir]
HERE="$(cd "$(dirname "$0")" && pwd)"; G=${1:?gemma gguf}; OUT=${2:-$HERE}; PROV=${PROV:-cuda}; D=${DEPTH:-1536}; N=${GEN:-256}; B=${BATCH:-512}
BB=$HERE/../../BatchBench/bin/Release/net11.0/BatchBench
run() {   # name, env assignments..., -- BatchBench args...
  local name=$1; shift; local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  env "${envs[@]}" timeout 3600 "$BB" "$G" --provider "$PROV" --depth $D --batch $B --engine 8 --gen $N --engine-out "$OUT/$name.ids" --log "$@" 2>&1 \
    | grep -E 'EstimateFootprint|decoder needs|Compiled|decoder:|engine:|error|rror|xception' > "$OUT/$name.txt"
}
run engine_d${D}_g${N}_ws2_concurrent_$PROV -- --slots 8 --ctx 8192 --window-slots 2
run engine_d${D}_g${N}_ws1_concurrent_$PROV -- --slots 8 --ctx 8192 --window-slots 1
run engine_d${D}_g${N}_ws2_serial_$PROV -- --slots 8 --ctx 8192 --window-slots 2 --serial
run engine_d${D}_g${N}_wsall_s2_serial_$PROV -- --slots 2 --ctx 8192 --serial
run engine_d${D}_g${N}_full_s2_serial_$PROV SHARPLIGHT_DISABLE_FEATURES=window_kv -- --slots 2 --ctx 2048 --serial
# The references concurrent on their 2 slots: two chats at a time, like the 2-window-slot runs above.
run engine_d${D}_g${N}_wsall_s2_concurrent_$PROV -- --slots 2 --ctx 8192
run engine_d${D}_g${N}_full_s2_concurrent_$PROV SHARPLIGHT_DISABLE_FEATURES=window_kv -- --slots 2 --ctx 2048
