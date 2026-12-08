#!/bin/bash
# #2436: alternated A/B of the BatchBench greedy step (Gemma 4 E4B FP8, RTX 4090): base (main) vs this branch, and this branch with
# SHARPLIGHT_NORM_FP8_THREADS=640 / 320. usage: BASE=<main BatchBench dir> NEW=<branch BatchBench dir> M=<checkpoint> ab2.sh
M=${M:-$HOME/models/hfsnap/gemma-4-E4B-it-FP8-dynamic}; O=${OUT:-${SCRATCH_2436:-$HOME/scratch/2436}/ab}; mkdir -p $O
BASE=${BASE:-${SCRATCH_2436:-$HOME/scratch/2436}/bb_base}; NEW=${NEW:-${SCRATCH_2436:-$HOME/scratch/2436}/bb_new}
run() { # tag dir rows depth env...
  local t=$1 bb=$2 r=$3 d=$4; shift 4
  env "$@" $bb/BatchBench $M --provider cuda --slots $r --ctx $((d + 256)) --depth $d --sizes $r --modes greedy --reps 60 --text 2>&1 | grep "^| [0-9]" | sed "s/^/$t r$r /"
}
for i in 1 2 3; do
  for rd in "64 1792" "16 4096"; do
    run base $BASE $rd A=1
    run new $NEW $rd A=1
    run t640 $NEW $rd SHARPLIGHT_NORM_FP8_THREADS=640
    run t320 $NEW $rd SHARPLIGHT_NORM_FP8_THREADS=320
  done
done | tee $O/ab2_$(date +%H%M).txt
