#!/bin/zsh
# #854 (benchmarks §315): profiled attention of a pp2048 prefill (4 passes of 512 rows) on Metal.
# usage: SHARPLIGHT_CLI=<path to Sharplight.Cli.dll> attn.sh <gguf> [env...]
# e.g. attn.sh gemma.gguf SHARPLIGHT_ATTN_FM_TM=0      (simdgroup-matrix fm)
#      attn.sh gemma.gguf SHARPLIGHT_ATTN_FM_TM_CFG=32,16,1   (tile experiment: queries, keys, device queries)
M=$1; shift
out=$(mktemp)
env "$@" SHARPLIGHT_MTL_PROFILE=1 SHARPLIGHT_PROFILE_TOP=5000 dotnet $SHARPLIGHT_CLI $M --provider metal --ctx 8192 --kv-type ${KVT:-q8_0} --batch 512 --bench 2048 > $out 2>&1
grep -E "mtl\]" $out | head -3
awk '/prefill T=2048 profile/{f=1} /decode.*profile/{f=0} f' $out > $out.pre
echo "attention $(grep attention $out.pre | awk '{s+=$1} END {print s}') ms, $(sed -n 2p $out.pre)"
rm -f $out $out.pre
