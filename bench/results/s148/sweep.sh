#!/bin/bash
# usage: sweep.sh <model> <out> ; env sets in ENVS separated by ;
export PATH=~/.dotnet:$PATH DOTNET_ROOT=~/.dotnet
M=$1; OUT=$2; SIZES=${SIZES:-1,2,4,5,6,8}
IFS=';' read -ra ES <<< "$ENVS"
for e in "${ES[@]}"; do
  echo "-- $e" >> $OUT
  env $e nice dotnet run --project bench/BatchBench -c Release --no-build -- $M --provider cuda --slots 8 --ctx 512 --sizes $SIZES --refill --warmup 64 --reps 64 2>&1 | grep "^| [0-9]" >> $OUT
done
