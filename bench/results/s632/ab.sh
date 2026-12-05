#!/bin/bash
# issue #632: BatchBench first timed steps after a forced idle, with and without the time-based warm-up.
# ab.sh <model> <out dir> <provider> [extra args]
set -u
model=$1; out=$2; prov=$3; shift 3
bb=${BB:-$(dirname "$0")/../../BatchBench/bin/Release/net11.0/BatchBench.dll}
mkdir -p "$out"
for arm in "off:--warmup-ms 0" "on:--warmup-ms 1000"; do
  name=${arm%%:*}; opts=${arm#*:}
  for idle in 0 8000; do
    rm -f "$out/$name-idle$idle.csv"
    dotnet "$bb" "$model" --provider "$prov" --sizes 1,4,16 --modes greedy,logits --reps 64 --idle-ms $idle $opts --dump-steps "$out/$name-idle$idle.csv" "$@" > "$out/$name-idle$idle.txt" 2> "$out/$name-idle$idle.err"
  done
done
