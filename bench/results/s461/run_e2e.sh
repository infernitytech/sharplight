#!/bin/bash
# s223/run_e2e.sh rerun on the 82-SM RTX PRO 4500 (#461): the defaults (Q4_K / Q5_K int8 MMA GEMM from 65 rows, Q6_K from 1024) against the old
# Blackwell rules (from 256 rows, Q6_K off), prefill (best and median of 5), interleaved with the order swapped every other round
# usage: run_e2e.sh <name> <model.gguf>; ROUNDS (3), LENS -> e2e_<name>_{old,new}_r<round>.txt
export DOTNET_ROOT=${DOTNET_ROOT:-$HOME/.dotnet}
cd "$(dirname "$0")"; CLI=../../../samples/Sharplight.Cli/bin/Release/net11.0/sharplight
NAME=$1; MODEL=$2
../../gpu_check.sh > "e2e_${NAME}_gpu.txt"
for r in $(seq ${ROUNDS:-3}); do
  order="old new"; [ $((r % 2)) = 0 ] && order="new old"
  for N in ${LENS:-96 128 192 256 512}; do for v in $order; do
    case $v in new) E=() ;; old) E=(SHARPLIGHT_NATIVE_MMQ_MIN_ROWS=256 SHARPLIGHT_NATIVE_MMQ_FORMATS=q4_k,q5_k,q8_0) ;; esac
    res=$(env "${E[@]}" timeout 1800 "$CLI" "$MODEL" --provider cuda --bench "$N" --ctx $((N + 256)) 2>&1 | grep -E '^prefill|rror|xception' | head -3)
    echo "[N=$N] ${res:-failed or timed out}" >> "e2e_${NAME}_${v}_r$r.txt"
  done; done
done
echo done > "e2e_$NAME.done"
