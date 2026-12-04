#!/bin/zsh
# usage: depth.sh <outdir>  (#976: llama.cpp decode at the depth Sharplight's --bench N decodes at, llama-bench -p 0 -n 128 -d 512,2048)
source "${ENV_SH:-bench/results/s297/env.sh}"
O=${1:-/tmp/s976}; mkdir -p $O
for r in 1 2; do for name in Q8 Q4 L8 G12; do
  m=${(P)name}; lextra=(); [[ $name == G12 ]] && lextra=(-ctk q8_0 -ctv q8_0)
  echo "=== round $r $name llama tensor depth $(uptime | sed 's/.*load/load/')" | tee -a $O/llama-depth.txt
  $LB -m $m -ngl 99 -fa 1 $lextra -p 0 -n 128 -d 512,2048 -r 3 2>&1 | grep -E "tg128" | tee -a $O/llama-depth.txt
done; done
