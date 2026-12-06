#!/bin/bash
# #1763: wave hold (serve --max-wave-hold-ms) against the default on the #1452 closed-loop cells where Sharplight's ITL p99 is far above
# vLLM's / llama-server's. Each checkpoint: default and hold back to back on the same build, through bench/s1452/serve.sh (closed + poisson).
# usage: bench/results/s1763/run.sh [label-glob]    env: OUT (this folder/<host>), MODELS_DIR (~/models/s1292), HOLD_MS (10000), VARIANTS ("default hold")
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; S=$HERE/../../s1452
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} SHARPLIGHT_VK_DEVICES=${SHARPLIGHT_VK_DEVICES:-0}
OUT=${OUT:-$HERE/$(hostname -s)}; M=${MODELS_DIR:-$HOME/models/s1292}; HOLD=${HOLD_MS:-10000}
while IFS='|' read -r label engine model concs; do
  [ $# -gt 0 ] && [[ $label != $1 ]] && continue
  for v in ${VARIANTS:-default hold}; do
    args=(); [ $v = hold ] && args=(--max-wave-hold-ms "$HOLD")
    echo "$(date +%T) $label.$v"
    SLOTS=64 CONCS="$concs" PHASES="closed poisson" OUT_DIR=$OUT "$S/serve.sh" "$engine" "$label.$v" "$M/$model" "${args[@]}" < /dev/null > "$OUT/$label.$v.run.log" 2>&1
    tail -2 "$OUT/$label.$v.run.log"
  done
done <<'CELLS'
qwen27b-nvfp4|sharplight-cuda|Qwen3.8-27B-NVFP4|4 16 64
qwen27b-w4a16|sharplight-cuda|Qwen3.8-27B-AWQ-INT4|4 16
qwen27b-q4_k_m|sharplight-vulkan|Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf|4 16
CELLS
echo ALLDONE
