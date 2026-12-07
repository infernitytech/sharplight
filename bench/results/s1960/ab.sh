#!/bin/bash
# #1960: alternated A/B of BatchBench decode steps (no profile). usage: ROWS=64 DEPTH=1792 ab.sh <checkpoint> <out> "<toggles A>" "<toggles B>" [rounds]
# Each toggle set is a space-separated list of NAME=VALUE (empty: defaults). Prints the greedy row of each run.
M=$1; O=$2; A=$3; B=$4; N=${5:-3}; R=${ROWS:-64}; D=${DEPTH:-1792}; C=$((D + 256))
BB=${BB:-../sharplight-server/bench/BatchBench/bin/Release/net11.0/BatchBench}
export PATH=$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet
mkdir -p $O
args() { for t in $1; do printf -- '--toggle %s ' "$t"; done; }
for i in $(seq $N); do
  for v in A B; do
    T=$([ $v = A ] && echo "$A" || echo "$B")
    $BB "$M" --provider cuda --slots $R --ctx $C --depth $D --sizes $R --modes greedy --reps 30 --text $(args "$T") > $O/${v}_r${R}_$i.txt 2>&1
    echo "$v round $i: $(grep -E "^\| $R " $O/${v}_r${R}_$i.txt)"
  done
done
