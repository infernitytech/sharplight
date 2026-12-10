#!/bin/bash
# prof.sh <label> <mixed> [env...]
S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/2437; mkdir -p $S; L=$1; M=$2; shift 2
cd $(git rev-parse --show-toplevel)
env "$@" ${BB:-../sharplight-server/bench/BatchBench/bin/Release/net11.0/BatchBench} ~/models/s1292/Qwen3.8-27B-NVFP4 --provider cuda --slots 64 --ctx 1100 --batch 2048 --modes greedy --reps 10 --text --mixed $M --profile 0 --profile-top 60 > $S/prof_$L.txt 2>&1
echo "== $L"; grep -E "delta_chunk|\| 0 \||rror|xception" $S/prof_$L.txt | sed 's/T=2048.*//'
