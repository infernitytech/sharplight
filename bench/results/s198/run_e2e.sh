#!/bin/bash
# Qwen3-8B Q4_K_M prefill (sharplight --bench N, best and median of 5) per variant, interleaved, ROUNDS (2) rounds:
#   def  lowering defaults (Blackwell: Q4_K/Q5_K int8 MMA GEMM from 256 rows, Q6_K on the f16 GEMMs)
#   mr65 SHARPLIGHT_NATIVE_MMQ_MIN_ROWS=65
#   q6   SHARPLIGHT_NATIVE_MMQ_FORMATS=q4_k,q5_k,q6_k,q8_0 (Q6_K on, from 256 rows)
#   all  both
# Same command as bench/s74_feed.sh's prefill line; one file per variant and round: <OUT (.)>/e2e_<variant>_r<round>.txt
export DOTNET_ROOT=${DOTNET_ROOT:-$HOME/.dotnet}
cd "$(dirname "$0")"; OUT=${OUT:-.}; mkdir -p "$OUT"; CLI=../../../samples/Sharplight.Cli/bin/Release/net11.0/sharplight
MODEL=${MODEL:-$HOME/models/gguf/Qwen3-8B/Qwen3-8B-Q4_K_M.gguf}
F=SHARPLIGHT_NATIVE_MMQ_FORMATS=q4_k,q5_k,q6_k,q8_0; M=SHARPLIGHT_NATIVE_MMQ_MIN_ROWS=65
../../gpu_check.sh > "$OUT/e2e_gpu.txt"
for r in $(seq ${ROUNDS:-2}); do for N in ${LENS:-128 256 512 2048}; do for v in def mr65 q6 all; do
  case $v in def) E=() ;; mr65) E=($M) ;; q6) E=($F) ;; all) E=($M $F) ;; esac
  res=$(env "${E[@]}" timeout 1800 "$CLI" "$MODEL" --provider cuda --bench "$N" --ctx $((N + 256)) 2>&1 | grep -E '^prefill|rror|xception' | head -3)
  echo "[N=$N] ${res:-failed or timed out}" >> "$OUT/e2e_${v}_r$r.txt"
done; done; done
echo done > "$OUT/run_e2e.done"
