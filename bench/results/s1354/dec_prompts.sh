#!/bin/bash
# #1354: 64-row decode steps of Qwen3-30B-A3B-NVFP4, bf16 against f32 per-item rows, over different prefills (random tokens / text, depths):
# does the decode difference follow the rows' format or the routing of the prefilled context?
M=~/models/hfsnap/Qwen3-30B-A3B-NVFP4; BB=bench/BatchBench/bin/Release/net11.0/BatchBench; O=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1354; mkdir -p $O
run() { # tag bf16 args...
  SHARPLIGHT_NATIVE_FP4_MOE_BF16_ROWS=$2 $BB $M --provider cuda --slots 64 --ctx 512 --sizes 64 --modes greedy --reps 20 --profile 64 --profile-mode greedy --profile-top 5 "${@:3}" > $O/p_$1.txt 2>&1
  echo "== $1 bf16=$2 ${*:3}: $(grep -E '^\| *64 \|' $O/p_$1.txt | cut -c1-80)"
  grep -E "matmul-id.*gemm_fp4" $O/p_$1.txt | awk '{print "   ", $1, $5, $6, $7, $8, $9}'; }
for args in "--depth 256" "--depth 128" "--depth 256 --text" "--depth 384 --text"; do
  for b in 0 1; do run "$(echo $args | tr -d ' -')_$b" $b $args; done
done
