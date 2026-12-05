#!/bin/bash
# issue #632: SpecBench per-pair times after a forced idle, with and without the time-based warm-up. spec.sh <model> <out dir> <provider> [extra]
set -u
model=$1; out=$2; prov=$3; shift 3
SB=${SB:-$(dirname "$0")/../../SpecBench/bin/Release/net11.0/SpecBench.dll}
mkdir -p "$out"
for arm in "off:--warmup-ms 0" "on:--warmup-ms 1000"; do
  name=${arm%%:*}; opts=${arm#*:}
  for idle in 0 8000; do
    rm -f "$out/$name-idle$idle.csv"
    dotnet "$SB" "$model" --provider "$prov" --method ngram --drafts 0,2 --depths 16,1024 --reps 5 --idle-ms $idle $opts --dump-steps "$out/$name-idle$idle.csv" "$@" > "$out/$name-idle$idle.txt" 2> "$out/$name-idle$idle.err"
  done
done
