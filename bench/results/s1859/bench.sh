#!/bin/bash
# usage: bench.sh <provider: cuda|vulkan> [groups]
eval "$(~/.dotnetup/dotnetup env script --shell bash --dotnet --dotnetup)" 2>/dev/null
export SHARPLIGHT_VK_DEVICES=0 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SHARPLIGHT_SCRATCH=$HOME/scratch/1859/tmp BENCH1166_DEVICE=vulkan SHARPLIGHT_TEST_PROVIDER=$1
[ -n "$2" ] && export SHARPLIGHT_GLINER_HEAD_GROUPS=$2
mkdir -p $SHARPLIGHT_SCRATCH
echo "provider=$1 groups=$2" >> $HOME/scratch/1859/results.txt
cd ${SHARPLIGHT_TREE:-.}/tests/Sharplight.Embeddings.Tests/bin/Release/net11.0 && ./Sharplight.Embeddings.Tests -method 'Sharplight.Embeddings.Tests.GlinerBench1859.Bench_gliner_small_64_texts' 2>&1 | tail -3
