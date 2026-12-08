#!/bin/bash
# prof.sh <label> [env...]: 2,048-row prompt profile of the 27B NVFP4 (8 x 256), grep of the GDN kernels
S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/2312; L=$1; shift
cd $(git rev-parse --show-toplevel)
env "$@" ../sharplight-server/bench/BatchBench/bin/Release/net11.0/BatchBench ~/models/s1292/Qwen3.8-27B-NVFP4 --provider cuda --slots 64 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed 0+256x8 --profile 0 --profile-top 60 > $S/prof_$L.txt 2>&1
grep -E "conv1d|conv_tokens|delta_chunk|\| 0 \||rror|xception" $S/prof_$L.txt
