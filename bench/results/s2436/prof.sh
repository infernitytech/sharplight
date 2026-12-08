#!/bin/bash
# #2436: per-kernel profiles of the Gemma 4 E4B FP8 decode step at 64 / 16 rows through s1943's profile.sh (CUDA, BatchBench greedy).
# usage (engine repository root, sharplight-server beside it): bench/results/s2436/prof.sh <tag> [NAME=VALUE toggles...]  ->  $OUT/<tag>/
# BB: BatchBench (default ../sharplight-server's Release build, -p:SharplightSource=local); M: checkpoint; OUT: output root.
eval "$(~/.dotnetup/dotnetup env script --shell bash --dotnet --dotnetup)" 2>/dev/null
T=$1; shift
export BB=${BB:-../sharplight-server/bench/BatchBench/bin/Release/net11.0/BatchBench} ONLY=sl OUT=${OUT:-$HOME/scratch/2436/prof}/$T
M=${M:-$HOME/models/hfsnap/gemma-4-E4B-it-FP8-dynamic}
env "$@" ROWS=64 DEPTH=1792 bash bench/results/s1943/profile.sh e4b-fp8 $M
env "$@" ROWS=16 DEPTH=4096 bash bench/results/s1943/profile.sh e4b-fp8 $M
grep -H "RmsNorm\|^| [0-9]" $OUT/*.txt
