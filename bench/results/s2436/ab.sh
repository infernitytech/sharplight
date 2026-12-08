#!/bin/bash
# #2436: alternated A/B of the BatchBench greedy step (Gemma 4 E4B FP8, RTX 4090): BASE (main build) vs NEW, an intermediate build (the
# butterfly maximum plus unrolled quantization rounds; SHARPLIGHT_NORM_FP8_UNROLLED=0, row "newloop", = the butterfly maximum alone).
# usage: BASE=<BatchBench dir> NEW=<BatchBench dir> M=<checkpoint> ab.sh
M=${M:-$HOME/models/hfsnap/gemma-4-E4B-it-FP8-dynamic}; O=${OUT:-$HOME/scratch/2436/ab}; mkdir -p $O
BASE=${BASE:-$HOME/scratch/2436/bb_base}; NEW=${NEW:-$HOME/scratch/2436/bb_new}
run() { # tag bb rows depth env...
  local t=$1 bb=$2 r=$3 d=$4; shift 4
  env "$@" $bb/BatchBench $M --provider cuda --slots $r --ctx $((d + 256)) --depth $d --sizes $r --modes greedy --reps 60 --text 2>&1 | grep "^| [0-9]" | sed "s/^/$t r$r /"
}
for i in 1 2 3; do
  for rd in "64 1792" "16 4096"; do
    run base $BASE $rd A=1
    run new $NEW $rd A=1
    run newloop $NEW $rd SHARPLIGHT_NORM_FP8_UNROLLED=0
  done
done | tee $O/ab_$(date +%H%M).txt
