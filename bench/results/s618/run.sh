#!/bin/bash
# Benchmarks §286 (#618): engine decode micro-batches over a local two-GPU split in one process (PipelineBench --devices 0,1).
# 68a2a82ba96a, 2x RTX PRO 4500 Blackwell (CUDA). Compare with §274.1's two-process rows (bench/results/s442/run.sh).
# usage: run.sh <model.gguf> <tag> [round]
set -u
M=$1; TAG=$2; R=${3:-1}
cd "$(dirname "$0")/../../.."
export PATH=~/.dotnet:$PATH DOTNET_ROOT=~/.dotnet
PB=bench/PipelineBench/bin/Release/net11.0/PipelineBench.dll
OUT=${OUT:-bench/results/s618}
COMMON="--provider cuda --gen 128 --reps 50 --prefill 128 --chunks 128 --tokens 8"
for S in 16 32 64; do
  CUDA_VISIBLE_DEVICES=0,1 dotnet $PB $M --devices 0,1 $COMMON --slots $S --sizes $((S/2)),$S --groups 1,2 --engine $S \
    > $OUT/$TAG-local2-s$S-r$R.txt 2>&1
done
