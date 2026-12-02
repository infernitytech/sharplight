#!/bin/zsh
# #262: Sharplight Metal vs llama.cpp b12774 Metal, docs/macos.md procedure, rounds interleaved (Apple GPU decode drifts between runs).
# env.sh (from s297) defines sl(), LB and Q8 / Q4 / L8 / G12; QW = Qwen2.5-0.5B-Instruct Q4_K_M (Qwen/Qwen2.5-0.5B-Instruct-GGUF).
source "${ENV_SH:-../s297/env.sh}"
QW=${QW:-~/models/gguf/Qwen2.5-0.5B/qwen2.5-0.5b-instruct-q4_k_m.gguf}
ROUNDS=${ROUNDS:-2}
MODELS=(${=MODELS:-Q8 Q4 QW L8 G12})

for r in $(seq $ROUNDS); do
for name in $MODELS; do
  m=${(P)name}
  extra=(); lextra=()
  [[ $name == G12 ]] && extra=(--ctx 8192 --kv-type q8_0) && lextra=(-ctk q8_0 -ctv q8_0)
  echo "=== $name round $r load $(sysctl -n vm.loadavg)"
  echo "=== $name llama tensor"
  $LB -m $m -ngl 99 -fa 1 $lextra -p 512 -n 128 -r 5 2>&1 | grep -E "pp512|tg128"
  echo "=== $name llama notensor"
  GGML_METAL_TENSOR_DISABLE=1 $LB -m $m -ngl 99 -fa 1 $lextra -p 512 -n 128 -r 5 2>&1 | grep -E "pp512|tg128"
  echo "=== $name sharplight"
  sl $m --provider metal $extra --bench 512 2>&1 | grep -E "^prefill"
  if [[ $name == G12 ]]; then
    echo "=== $name sharplight residency=0"
    SHARPLIGHT_MTL_RESIDENCY_SET=0 sl $m --provider metal $extra --bench 512 2>&1 | grep -E "^prefill"
  fi
done
done
