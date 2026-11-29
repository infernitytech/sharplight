#!/bin/bash
# #391: this branch's defaults (Q6_K on the int8 MMA GEMM from 1024 rows on Blackwell, the lower range lowered as with Q6_K off) against
# Q6_K off the int8 GEMMs (SHARPLIGHT_NATIVE_MMQ_FORMATS=q4_k,q5_k,q8_0 = main's Blackwell rules), Qwen3-8B Q4_K_M prefill, interleaved,
# ROUNDS (3) rounds -> ${OUT:-ab}/e2e_{new,off}_r<round>.txt
export DOTNET_ROOT=${DOTNET_ROOT:-$HOME/.dotnet}
cd "$(dirname "$0")"; O=${OUT:-ab}; mkdir -p $O; CLI=../../../samples/Sharplight.Cli/bin/Release/net11.0/sharplight
MODEL=${MODEL:-$HOME/models/gguf/Qwen3-8B/Qwen3-8B-Q4_K_M.gguf}
../../gpu_check.sh > $O/e2e_gpu.txt
for r in $(seq ${ROUNDS:-3}); do for N in ${LENS:-96 512 1024 2048 4096 8192}; do for v in new off; do
  case $v in new) E=() ;; off) E=(SHARPLIGHT_NATIVE_MMQ_FORMATS=q4_k,q5_k,q8_0) ;; esac
  res=$(env "${E[@]}" timeout 1800 "$CLI" "$MODEL" --provider cuda --bench "$N" --ctx $((N + 256)) 2>&1 | grep -E '^prefill|rror|xception' | head -3)
  echo "[N=$N] ${res:-failed or timed out}" >> "$O/e2e_${v}_r$r.txt"
done; done; done
echo done > $O/run_ab.done
