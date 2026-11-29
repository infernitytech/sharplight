#!/bin/bash
# The new defaults (#388) against the old Blackwell rules (Q4_K / Q5_K from 256 rows, Q6_K off; the model has no Q8_0), Qwen3-8B
# Q4_K_M prefill, interleaved, ROUNDS (2) rounds -> new/e2e_{new,old}_r<round>.txt
export DOTNET_ROOT=${DOTNET_ROOT:-$HOME/.dotnet}
cd "$(dirname "$0")"; mkdir -p new; CLI=../../../samples/Sharplight.Cli/bin/Release/net11.0/sharplight
MODEL=${MODEL:-$HOME/models/gguf/Qwen3-8B/Qwen3-8B-Q4_K_M.gguf}
../../gpu_check.sh > new/e2e_gpu.txt
for r in $(seq ${ROUNDS:-2}); do for N in ${LENS:-96 128 512 1024 2048 8192}; do for v in old new; do
  case $v in new) E=() ;; old) E=(SHARPLIGHT_NATIVE_MMQ_MIN_ROWS=256 SHARPLIGHT_NATIVE_MMQ_FORMATS=q4_k,q5_k,q8_0) ;; esac
  res=$(env "${E[@]}" timeout 1800 "$CLI" "$MODEL" --provider cuda --bench "$N" --ctx $((N + 256)) 2>&1 | grep -E '^prefill|rror|xception' | head -3)
  echo "[N=$N] ${res:-failed or timed out}" >> "new/e2e_${v}_r$r.txt"
done; done; done
echo done > new/run_new.done
