#!/bin/bash
# usage: sweep.sh <checkout> <model> <out> ; env sets in ENVS separated by ;  (benchmarks section 218, #217)
export DOTNET_ROOT=${DOTNET_ROOT:-$HOME/.dotnet}; export PATH=$DOTNET_ROOT:$PATH
D=$1; M=$2; OUT=$(realpath -m $3); SIZES=${SIZES:-1,2,3,4,6,8}
IFS=';' read -ra ES <<< "$ENVS"
for e in "${ES[@]}"; do
  echo "-- $D $e" >> $OUT
  (cd $D && env $e nice dotnet run --project bench/BatchBench -c Release --no-build -- $M --provider cuda --slots 8 --ctx 512 --sizes $SIZES --refill --warmup 64 --reps 64 2>&1 | grep "^| [0-9]" >> $OUT)
done
