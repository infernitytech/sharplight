#!/bin/bash
# usage: ab.sh <provider> <rounds> "<types>" [ENV=value ...]: gemm_cm2 cond vs always (SHARPLIGHT_GEMM_MACROS=GEMM_FETCH_ALWAYS=0 / 1)
# in ABBA order per type and round (cond, always, always, cond), all §139 / §241.3 shapes in one process each; absolute times
# drift by up to ~8 % over minutes on the RTX 4090, so compare within a round (summarize.py). Prints "round variant type shape us".
P=$1; R=$2; TYPES=$3; shift 3
export SHAPES=${SHAPES:-"5120,17408;17408,5120;5120,6144;4096,14336;14336,4096;4096,4096;14336,1024;17408,2048;8192,2048;4096,1024"}
D=$(dirname "$0")
for r in $(seq 1 $R); do
  for t in $TYPES; do
    VARIANTS="cond always always cond" "$D/../s190/sweep.sh" $P 1 $t "$@" | sed "s/^r1 /r$r /"
  done
done
