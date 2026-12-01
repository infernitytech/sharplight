#!/bin/bash
# Benchmarks §274 (#442): engine decode micro-batches (InferenceEngine lanes) with one GPU per pipeline stage.
# 68a2a82ba96a, 2x RTX PRO 4500 Blackwell (CUDA). Stage 1 (coordinator, local CUDA stage) on GPU 0, stage 2 (segment worker) on GPU 1.
# usage: run.sh <model.gguf> <tag> [round]
set -u
M=$1; TAG=$2; R=${3:-1}
cd "$(dirname "$0")/../../.."
export PATH=~/.dotnet:$PATH DOTNET_ROOT=~/.dotnet
CLI=samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli
PB=bench/PipelineBench/bin/Release/net11.0/PipelineBench.dll
OUT=${OUT:-bench/results/s442}   # OUT=bench/results/s602 for #602's rerun
COMMON="--provider cuda --gen 128 --reps 50 --prefill 128 --chunks 128 --tokens 8"
CUDA_VISIBLE_DEVICES=1 $CLI segment-worker $M --provider cuda --listen 127.0.0.1:7191 > $OUT/$TAG-worker-r$R.log 2>&1 &
WPID=$!
until (exec 3<>/dev/tcp/127.0.0.1/7191) 2>/dev/null; do kill -0 $WPID || exit 1; sleep 2; done
for S in 16 32 64; do
  # two stages, one GPU each: 1 lane of S slots vs 2 lanes of S/2
  CUDA_VISIBLE_DEVICES=0 dotnet $PB $M --workers 127.0.0.1:7191 $COMMON --slots $S --sizes $((S/2)),$S --groups 1,2 --engine $S \
    > $OUT/$TAG-pipeline-s$S-r$R.txt 2>&1
  # one process on one GPU
  CUDA_VISIBLE_DEVICES=0 dotnet $PB $M $COMMON --slots $S --sizes $((S/2)),$S --groups 1,2 --engine $S \
    > $OUT/$TAG-one-gpu-s$S-r$R.txt 2>&1
done
kill $WPID; wait $WPID 2>/dev/null
