#!/bin/bash
# #1688: per-launch µs of Qwen3-30B-A3B-NVFP4's grouped FP4 expert GEMMs (gemm_fp4_native F4_MOE) at 1 / 4 / 16 decode rows, main's kernel
# ("before") against this branch's ("after"), interleaved rounds. BEFORE / AFTER: BatchBench build directories (the kernel is embedded in
# Sharplight.Shaders.dll). SHARPLIGHT_MOE_MMVQ_MAX=1 SHARPLIGHT_MOE_MV_MAX=1 put 1 / 4 rows (8 / 32 items) on the grouped GEMM too (by default they run the
# per-item int-dot matvec, moe_mmvq); 16 rows (128 items) take the grouped GEMM by default.
M=~/models/hfsnap/Qwen3-30B-A3B-NVFP4; O=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1688; mkdir -p $O
for round in $(seq 1 ${ROUNDS:-2}); do
  for k in before after; do
    d=$([ $k = before ] && echo "$BEFORE" || echo "$AFTER")
    SHARPLIGHT_MOE_MMVQ_MAX=1 SHARPLIGHT_MOE_MV_MAX=1 timeout 900 $d/BatchBench $M --provider cuda --slots 16 --ctx 512 --sizes ${SIZES:-1,4,16} --modes greedy --reps 20 \
      --profile ${SIZES:-1,4,16} --profile-mode greedy --profile-top 6 > $O/${k}_$round.txt 2>&1
    echo "== $k round $round"
    grep -E "^\| [0-9]|--- profile|matmul-id" $O/${k}_$round.txt | awk '/matmul-id/ {printf "    %.2f us/launch (min %s)  %s %s %s %s\n", $1*1000/($4+0), $6, $8, $9, $(NF-2), $(NF-1); next} {print}'
  done
done
