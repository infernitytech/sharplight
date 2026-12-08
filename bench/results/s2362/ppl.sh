#!/bin/bash
# #2362: PplBench of Gemma 4 E4B FP8 through the decode kernels (chunk 16 / 64), A = this branch, B = the given toggles (SHARPLIGHT_F16_SLICES_RANGE_FIX=0), KL of A vs B.
# usage (repository root): M=<gemma-4-E4B-it-FP8-dynamic> TAG=<name> bench/results/s2362/ppl.sh NAME=VALUE...   ->  bench/results/s2362/ppl/
O=bench/results/s2362/ppl; mkdir -p $O; D=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/2362; mkdir -p $D
PB=bench/PplBench/bin/Release/net11.0/PplBench
T=$HOME/models/wikitext/wikitext-2-raw/wiki.test.raw
for c in 16 64; do
  $PB "$M" --text $T --provider cuda --seq 512 --chunk $c --tokens 8192 --score-from 256 --dump $D/new$c.f16 --dump-seqs 16 > $O/${TAG}_new$c.txt 2>&1
  env "$@" $PB "$M" --text $T --provider cuda --seq 512 --chunk $c --tokens 8192 --score-from 256 --dump $D/old$c.f16 --dump-seqs 16 > $O/${TAG}_old$c.txt 2>&1
  $PB --compare $D/new$c.f16 $D/old$c.f16 --seq 512 --score-from 256 > $O/${TAG}_compare$c.txt 2>&1
done
tail -n 3 $O/${TAG}_*.txt
