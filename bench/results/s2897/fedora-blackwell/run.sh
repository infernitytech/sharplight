#!/bin/bash
# usage: run.sh <tag> <S> [extra args]
tag=$1; S=$2; shift 2
out=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/2897
cd "$(dirname "$0")"/../../../../../sharplight-server  # sharplight-server checkout beside sharplight
dotnet bench/BatchBench/bin/Release/net11.0/BatchBench.dll ~/models/s1292/Qwen4-35B-A3B-NVFP4 --slots 4 --ctx 9216 --batch 2048 --text \
  --mixed 0+2048@$S --provider cuda --profile 0 --profile-top 400 --dump-tokens $out/tok_${tag}_p$S.txt "$@" > $out/${tag}_p$S.txt 2>&1
echo "$tag S=$S exit $?"
