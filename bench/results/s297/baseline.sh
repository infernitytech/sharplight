#!/bin/zsh
# env.sh defines sl() (the CLI), LB (llama-bench) and the GGUF paths Q8 / Q4 / L8 / G12.
source "${ENV_SH:-./env.sh}"

for name in Q8 Q4 L8 G12; do
  m=${(P)name}
  extra=()
  [[ $name == G12 ]] && extra=(--ctx 8192 --kv-type q8_0)
  lextra=()
  [[ $name == G12 ]] && lextra=(-ctk q8_0 -ctv q8_0)
  echo "=== $name llama tensor"
  $LB -m $m -ngl 99 -fa 1 $lextra -p 512 -n 128 -r 3 2>&1 | grep -E "pp512|tg128"
  echo "=== $name llama notensor"
  GGML_METAL_TENSOR_DISABLE=1 $LB -m $m -ngl 99 -fa 1 $lextra -p 512 -n 128 -r 3 2>&1 | grep -E "pp512|tg128"
  for r in 1 2; do for a in 0 1; do
    echo "=== $name sharplight async=$a round $r"
    SHARPLIGHT_MTL_ASYNC=$a sl $m --provider metal $extra --bench 512 2>&1 | grep -E "^prefill"
  done; done
done
