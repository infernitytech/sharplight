#!/bin/bash
# #461, final build: the defaults (64-row tiles for Q4_K / Q5_K at 129-192 rows) against 128-row tiles (SHARPLIGHT_NATIVE_MMQ_BM=128, the
# rule before) and 64-row tiles everywhere (=64), prefill (best and median of 5), order rotated every round
# usage: run_tile.sh <name> <model.gguf>; ROUNDS (3), LENS -> tile_<name>_{def,bm128,bm64}_r<round>.txt
export DOTNET_ROOT=${DOTNET_ROOT:-$HOME/.dotnet}
cd "$(dirname "$0")"; CLI=../../../samples/Sharplight.Cli/bin/Release/net11.0/sharplight
NAME=$1; MODEL=$2
../../gpu_check.sh > "tile_${NAME}_gpu.txt"
for r in $(seq ${ROUNDS:-3}); do
  case $((r % 3)) in 1) order="bm128 def bm64" ;; 2) order="def bm64 bm128" ;; 0) order="bm64 bm128 def" ;; esac
  for N in ${LENS:-96 128 144 160 176 192 208 224}; do for v in $order; do
    case $v in def) E=() ;; bm128) E=(SHARPLIGHT_NATIVE_MMQ_BM=128) ;; bm64) E=(SHARPLIGHT_NATIVE_MMQ_BM=64) ;; esac
    res=$(env "${E[@]}" timeout 1800 "$CLI" "$MODEL" --provider cuda --bench "$N" --ctx $((N + 256)) 2>&1 | grep -E '^prefill|rror|xception' | head -3)
    echo "[N=$N] ${res:-failed or timed out}" >> "tile_${NAME}_${v}_r$r.txt"
  done; done
done
echo done > "tile_$NAME.done"
