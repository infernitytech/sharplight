#!/bin/bash
# usage: ab.sh <model> <rows> <depth> <variants...>   (each variant = value of SHARPLIGHT_CUDA_PDL_WAVES); BB_ARGS: extra BatchBench args
M=$1; R=$2; D=$3; shift 3
BB=${BB:-../sharplight-server/bench/BatchBench/bin/Release/net11.0/BatchBench}   # sharplight-server: dotnet build bench/BatchBench -c Release -p:SharplightSource=local
export PATH=$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet
for v in "$@"; do
  SHARPLIGHT_CUDA_PDL_WAVES=$v $BB "$M" --provider cuda --slots $R --ctx $((D+256)) --depth $D --sizes $R --modes greedy --reps 40 --text $BB_ARGS 2>&1 | grep -E "^\| $R " | sed "s/^/W=$v /"
done
