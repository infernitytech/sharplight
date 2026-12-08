#!/bin/bash
# #610: the int8 MMA GEMM's 64-row tiles on the 188-SM RTX PRO 6000 (after #612's tail skip). Variants, order rotated every round:
#   def    = the defaults (Q4_K / Q5_K on the int8 GEMM from 96 rows above 128 SMs, 128-row tiles above 64 rows)
#   m65    = SHARPLIGHT_NATIVE_MMQ_MIN_ROWS=65 (Q6_K kept off, as in s223: FORMATS=q4_k,q5_k,q8_0), default tiles
#   m65bm64 = as m65 with SHARPLIGHT_NATIVE_MMQ_BM=64 (64-row tiles for every batch)
# At N >= 96 m65 equals def and m65bm64 equals plain BM=64.
# usage: run_tile.sh <name> <model.gguf>; ROUNDS (3), LENS -> tile_<name>_<variant>_r<round>.txt
export DOTNET_ROOT=${DOTNET_ROOT:-$HOME/.dotnet}
cd "$(dirname "$0")"; CLI=../../../samples/Sharplight.Cli/bin/Release/net11.0/sharplight
NAME=$1; MODEL=$2
../../gpu_check.sh > "tile_${NAME}_gpu.txt"
for r in $(seq ${ROUNDS:-3}); do
  case $((r % 3)) in 1) order="m65 def m65bm64" ;; 2) order="def m65bm64 m65" ;; 0) order="m65bm64 m65 def" ;; esac
  for N in ${LENS:-66 72 80 88 96 112 128 144 160 176 192 208 224}; do for v in $order; do
    case $v in
      def) E=() ;;
      m65) E=(SHARPLIGHT_NATIVE_MMQ_MIN_ROWS=65 SHARPLIGHT_NATIVE_MMQ_FORMATS=q4_k,q5_k,q8_0) ;;
      m65bm64) E=(SHARPLIGHT_NATIVE_MMQ_MIN_ROWS=65 SHARPLIGHT_NATIVE_MMQ_FORMATS=q4_k,q5_k,q8_0 SHARPLIGHT_NATIVE_MMQ_BM=64) ;;
    esac
    res=$(env "${E[@]}" timeout 1800 "$CLI" "$MODEL" --provider cuda --bench "$N" --ctx $((N + 256)) 2>&1 | grep -E '^prefill|rror|xception' | head -3)
    echo "[N=$N] ${res:-failed or timed out}" >> "tile_${NAME}_${v}_r$r.txt"
  done; done
done
../../gpu_check.sh >> "tile_${NAME}_gpu.txt"
echo done > "tile_$NAME.done"
