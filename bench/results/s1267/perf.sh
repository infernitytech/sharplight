#!/bin/bash
# #1267: Qwen3-30B-A3B-NVFP4 64-row decode step and 2,048-row prompt step (8 x 256), expert stacks planar (default) vs blocks
# (SHARPLIGHT_FP4_PLANAR=0), alternating, two rounds. Raw outputs in $SHARPLIGHT_SCRATCH/s1267.
cd "$(git rev-parse --show-toplevel)"
export PATH=~/.dotnet:$PATH DOTNET_ROOT=~/.dotnet
O=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1267; mkdir -p $O
BB=bench/BatchBench/bin/Release/net11.0/BatchBench
M=~/models/hfsnap/Qwen3-30B-A3B-NVFP4
for round in 1 2; do for planar in 1 0; do
  echo "== decode 64 rows, planar $planar ($round)"
  SHARPLIGHT_FP4_PLANAR=$planar $BB $M --provider cuda --slots 64 --ctx 512 --depth 256 --sizes 64 --modes greedy --reps 20 --text \
    --profile 64 --profile-mode greedy --profile-top 60 > $O/d_${planar}_$round.txt 2>&1
  grep -E "^\| *64 \|" $O/d_${planar}_$round.txt; grep -E "GPU time|matmul-id.*(gemm_fp4|quantize|mmvq)" $O/d_${planar}_$round.txt | awk '{print $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11}'
  echo "== prompt 2048 rows, planar $planar ($round)"
  SHARPLIGHT_FP4_PLANAR=$planar $BB $M --provider cuda --slots 8 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed 0+256x8 \
    --profile 0 --profile-top 60 > $O/m_${planar}_$round.txt 2>&1
  grep -E "^\| *0 \|" $O/m_${planar}_$round.txt | cut -c1-90; grep -E "GPU time|matmul-id.*(gemm_fp4|quantize)" $O/m_${planar}_$round.txt | awk '{print $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11}'
done; done
