#!/bin/zsh
# usage: run.sh <outdir>  (#976, release gate 5: the §297 procedure at pp512 + pp2048 on the release candidate)
# env.sh (bench/results/s297/env.sh) defines sl(), LB and the GGUF paths Q8 / Q4 / L8 / G12.
source "${ENV_SH:-bench/results/s297/env.sh}"
O=${1:-/tmp/s976}; mkdir -p $O
for r in $(seq 1 ${ROUNDS:-2}); do
  for name in Q8 Q4 L8 G12; do
    m=${(P)name}
    extra=(); lextra=()
    [[ $name == G12 ]] && extra=(--ctx 8192 --kv-type q8_0) && lextra=(-ctk q8_0 -ctv q8_0)
    echo "=== round $r $name llama tensor"" $(uptime | sed "s/.*load/load/")" | tee -a $O/llama.txt
    $LB -m $m -ngl 99 -fa 1 $lextra -p 512,2048 -n 128 -r 3 2>&1 | grep -E "pp[0-9]+|tg128" | tee -a $O/llama.txt
    echo "=== round $r $name llama notensor"" $(uptime | sed "s/.*load/load/")" | tee -a $O/llama.txt
    GGML_METAL_TENSOR_DISABLE=1 $LB -m $m -ngl 99 -fa 1 $lextra -p 512,2048 -n 128 -r 3 2>&1 | grep -E "pp[0-9]+|tg128" | tee -a $O/llama.txt
    for n in 512 2048; do
      echo "=== round $r $name sharplight $n"" $(uptime | sed "s/.*load/load/")" | tee -a $O/sharplight.txt
      sl $m --provider metal $extra --bench $n 2>&1 | grep -E "^prefill" | tee -a $O/sharplight.txt
    done
  done
done
