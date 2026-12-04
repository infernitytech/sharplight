#!/bin/bash
# #791: gemm_cm2's part-filled last token tile (GEMM_SKIP kernel + the deeper K split, the default) against the plain kernel with the
# old split (SHARPLIGHT_GEMM_SKIP=0, main before #791), end-to-end prefill best and median of 5, order rotated every round.
# usage: run_tile.sh <name> <model.gguf>; ROUNDS (3), LENS, VARIANTS -> tile_<name>_<variant>_r<round>.txt
export DOTNET_ROOT=${DOTNET_ROOT:-$HOME/.dotnet}
cd "$(dirname "$0")"; CLI=../../../samples/Sharplight.Cli/bin/Release/net11.0/sharplight
NAME=$1; MODEL=$2
../../gpu_check.sh > "tile_${NAME}_gpu.txt"
V=(${VARIANTS:-old def})
for r in $(seq ${ROUNDS:-3}); do
  order=("${V[@]:$((r % ${#V[@]}))}" "${V[@]:0:$((r % ${#V[@]}))}")
  for N in ${LENS:-96 128 144 160 176 192 208 224 240 256}; do for v in "${order[@]}"; do
    case $v in
      old) E=(SHARPLIGHT_GEMM_SKIP=0) ;;
      def) E=() ;;
    esac
    res=$(env "${E[@]}" timeout 1800 "$CLI" "$MODEL" --provider cuda --bench "$N" --ctx $((N + 256)) 2>&1 | grep -E '^prefill|rror|xception' | head -3)
    echo "[N=$N] ${res:-failed or timed out}" >> "tile_${NAME}_${v}_r$r.txt"
  done; done
done
echo done > "tile_$NAME.done"
