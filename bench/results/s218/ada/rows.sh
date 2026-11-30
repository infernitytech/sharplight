#!/bin/bash
# usage: rows.sh <checkout> <model> <out-prefix> [sizes]: per-kernel minima and step times by SHARPLIGHT_MMVQ_CUDA_ROWS_TABLE (benchmarks section 218.4, #446)
export DOTNET_ROOT=${DOTNET_ROOT:-$HOME/.dotnet}; export PATH=$DOTNET_ROOT:$PATH
D=$1; M=$2; O=$(realpath -m $3); S=${4:-2,4,8}
for t in default 2:1,4:1,8:1,d2:1,d4:1,d8:1 2:2,4:2,8:2,d2:2,d4:2,d8:2 4:4,8:4,d4:4,d8:4; do
  e="X=1"; [ $t != default ] && e="SHARPLIGHT_MMVQ_CUDA_ROWS_TABLE=$t"
  (cd $D && env $e SHARPLIGHT_CUDA_KQ_SKINNY=0 dotnet run --project bench/BatchBench -c Release --no-build -- $M --provider cuda --slots 8 --ctx 512 --sizes $S --refill --warmup 32 --reps 64 --profile $S) > $O.${t//[:,]/_}.txt 2>&1
done
