#!/bin/bash
# #1275: Qwen3-30B-A3B-NVFP4 PPL at 2,048-row steps and prompt steps (BatchBench --mixed 0+Nx8, as bench/results/s1160/mix.sh) on the RTX PRO 6000.
# usage (repo root): bench/results/s1275/steps.sh > bench/results/s1275/steps.log
M=~/models/hfsnap/Qwen3-30B-A3B-NVFP4; S=/tmp/sharplight/s1275; mkdir -p $S  # raw outputs copied to steps/
P=bench/PplBench/bin/Release/net11.0/PplBench; BB=bench/BatchBench/bin/Release/net11.0/BatchBench
uptime; nvidia-smi --query-gpu=name,clocks.sm,power.limit --format=csv,noheader
nvidia-smi pmon -s u -d 1 > bench/results/s1275/steps.pmon.txt 2>&1 & PM=$!   # foreign SM use during the sweep (bench/s234_foreign.py)
echo "== ppl chunk 2048"; timeout 1200 $P $M --text ~/data/wikitext2_test.txt --provider cuda --seq 2048 --chunk 2048 --tokens 8192 2>&1 | grep -E "predictions"
mix() { # tag slots spec
  env "${@:4}" $BB $M --provider cuda --slots $2 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed $3 --profile 0 --profile-top 60 > $S/m_$1.txt 2>&1
  grep -E "^\| *0 \|" $S/m_$1.txt | cut -c1-90; grep -E "GPU time|matmul-id.*(gemm_fp4|quantize)" $S/m_$1.txt | awk '{print $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11}'; }
for i in 1 2; do for spec in 0+32x8 0+48x8 0+64x8 0+128x8 0+256x8 0+256x4; do
  echo "== mixed $spec slots 8 ($i)"; mix ${spec}_8_$i 8 $spec
done; done
for i in 1 2; do echo "== mixed 0+256x8 slots 64 ($i)"; mix 0+256x8_64_$i 64 0+256x8; done
# the routing tile, by override (§346's sweep): 32-row against 128-row from 32 items per expert
for spec in 0+64x8 0+128x8 0+256x8; do for T in 32 128; do
  echo "== mixed $spec tile $T"; mix ${spec}_t$T 8 $spec SHARPLIGHT_NATIVE_FP4_MOE_TILE=$T
done; done
kill $PM; python3 bench/s234_foreign.py bench/results/s1275/steps.pmon.txt
echo STEPSDONE
