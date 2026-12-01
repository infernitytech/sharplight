#!/bin/bash
# #461: the defaults against 64-row tiles for every batch (SHARPLIGHT_NATIVE_MMQ_BM=64), prefill (best and median of 5), rotated order
# usage: run_bm.sh <name> <model.gguf>; ROUNDS (3), LENS -> bm_<name>_{new,bm64}_r<round>.txt
export DOTNET_ROOT=${DOTNET_ROOT:-$HOME/.dotnet}
cd "$(dirname "$0")"; CLI=../../../samples/Sharplight.Cli/bin/Release/net11.0/sharplight
NAME=$1; MODEL=$2
../../gpu_check.sh > "bm_${NAME}_gpu.txt"
for r in $(seq ${ROUNDS:-3}); do
  order="new bm64"; [ $((r % 2)) = 0 ] && order="bm64 new"
  for N in ${LENS:-66 80 96 128 144 160 192 224}; do for v in $order; do
    case $v in new) E=() ;; bm64) E=(SHARPLIGHT_NATIVE_MMQ_BM=64) ;; esac
    res=$(env "${E[@]}" timeout 1800 "$CLI" "$MODEL" --provider cuda --bench "$N" --ctx $((N + 256)) 2>&1 | grep -E '^prefill|rror|xception' | head -3)
    echo "[N=$N] ${res:-failed or timed out}" >> "bm_${NAME}_${v}_r$r.txt"
  done; done
done
echo done > "bm_$NAME.done"
