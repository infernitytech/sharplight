#!/bin/bash
# #612: the int8 MMA GEMM's part-filled token tiles (MQN_SKIP, default) against the kernel without it (MQN_SKIP=0), with the #461 rule
# (64-row tiles for Q4_K / Q5_K at 129-192 rows, `def`) and with 128-row tiles for every batch (SHARPLIGHT_NATIVE_MMQ_BM=128, `bm128`), prefill best and median of 5, order rotated every round.
# usage: run_tile.sh <name> <model.gguf>; ROUNDS (3), LENS, VARIANTS -> tile_<name>_<variant>_r<round>.txt
export DOTNET_ROOT=${DOTNET_ROOT:-$HOME/.dotnet}
cd "$(dirname "$0")"; CLI=../../../samples/Sharplight.Cli/bin/Release/net11.0/sharplight
NAME=$1; MODEL=$2
../../gpu_check.sh > "tile_${NAME}_gpu.txt"
V=(${VARIANTS:-old def bm128})
for r in $(seq ${ROUNDS:-3}); do
  order=("${V[@]:$((r % ${#V[@]}))}" "${V[@]:0:$((r % ${#V[@]}))}")
  for N in ${LENS:-96 128 144 160 176 192 208 224}; do for v in "${order[@]}"; do
    case $v in
      old) E=(SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_SKIP=0) ;;
      def) E=() ;;
      bm128) E=(SHARPLIGHT_NATIVE_MMQ_BM=128) ;;
      bm64) E=(SHARPLIGHT_NATIVE_MMQ_BM=64) ;;
      old128) E=(SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_SKIP=0 SHARPLIGHT_NATIVE_MMQ_BM=128) ;;
    esac
    res=$(env "${E[@]}" timeout 1800 "$CLI" "$MODEL" --provider cuda --bench "$N" --ctx $((N + 256)) 2>&1 | grep -E '^prefill|rror|xception' | head -3)
    echo "[N=$N] ${res:-failed or timed out}" >> "tile_${NAME}_${v}_r$r.txt"
  done; done
done
echo done > "tile_$NAME.done"
