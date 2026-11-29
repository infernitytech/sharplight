#!/bin/bash
# base (main) vs #290 on granite-4.0-h-tiny Q8_0 prefill 512, 16 threads, profiled op tables.
# usage: BASE=<main checkout> bench/results/s169/ab.sh
M=$HOME/models/gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q8_0.gguf
NEW=${NEW:-$PWD}
OUT=${OUT:-bench/results/s169}
for r in ${ROUNDS:-1 2}; do for b in base new; do
  d=$NEW; [ $b = base ] && d=$BASE
  SHARPLIGHT_CPU_PROFILE=1 SHARPLIGHT_CPU_THREADS=16 taskset -c ${CORES:-80-95} dotnet $d/samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll $M --cpu --batch 512 --bench 512 > $OUT/$b.$r.txt 2>&1
  echo "$r $b $(grep -o "best [0-9]* ms = [0-9.]* tok/s" $OUT/$b.$r.txt | head -1) load=$(cut -d' ' -f1 /proc/loadavg)"
done; done
