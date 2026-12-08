#!/bin/bash
# #1426: Qwen3-30B-A3B-NVFP4 prompt and decode steps, main's down-projection kernel ("before": the plain persistent tile, no L2 hint, 4-byte bf16
# stores, every fragment's products) against this branch's defaults ("after"), interleaved, three rounds; raw BatchBench outputs to steps/ (not kept).
# usage (repo root): bench/results/s1426/steps.sh > bench/results/s1426/steps.log
M=~/models/hfsnap/Qwen3-30B-A3B-NVFP4; BB=bench/BatchBench/bin/Release/net11.0/BatchBench; O=bench/results/s1426/steps; mkdir -p $O
BEFORE="SHARPLIGHT_NATIVE_FP4_MOE_SINGLE_FORM=0 SHARPLIGHT_NATIVE_FP4_MOE_WEIGHT_HINT=0 SHARPLIGHT_NATIVE_FP4_BF16_VEC=0 SHARPLIGHT_NATIVE_FP4_MOE_FSKIP=0"
uptime; nvidia-smi --query-gpu=name,clocks.sm,power.limit --format=csv,noheader
mix() { # tag spec env...
  env "${@:3}" $BB $M --provider cuda --slots 8 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed $2 --profile 0 --profile-top 30 > $O/m_$1.txt 2>&1
  echo "== $1 $2 ${*:3}"; grep -E "^\| *0 \|" $O/m_$1.txt | cut -c1-90
  grep -E "GPU time|matmul-id.*fp4|Add\]\+RmsNorm" $O/m_$1.txt | awk '{print $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12}'; }
dec() { # tag rows env...
  env "${@:3}" $BB $M --provider cuda --slots 64 --ctx 512 --depth 256 --sizes $2 --modes greedy --reps 20 --text --profile $2 --profile-mode greedy --profile-top 30 > $O/d_$1.txt 2>&1
  echo "== $1 decode $2 ${*:3}"; grep -E "^\| *$2 \|" $O/d_$1.txt | cut -c1-110
  grep -E "GPU time|matmul-id.*fp4|Add\]\+RmsNorm" $O/d_$1.txt | awk '{print $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12}'; }
for i in 1 2 3; do
  for spec in 0+32x8 0+64x8 0+128x8 0+256x8; do
    mix before_${spec}_$i $spec $BEFORE; mix after_${spec}_$i $spec X=1
  done
  for rows in 16 64; do dec before_${rows}_$i $rows $BEFORE; dec after_${rows}_$i $rows X=1; done
done
echo STEPSDONE
