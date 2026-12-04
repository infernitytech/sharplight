#!/bin/bash
# #1349: Qwen3-30B-A3B-NVFP4 wikitext-2 PPL at 2,048-row steps with the router ([2048 -> 128] f16) on the narrow form of the hand-written
# f16 GEMM, by K chunk of its accumulation (SHARPLIGHT_NATIVE_F16_NARROW_KCHUNK; 0 = one accumulator over the whole K, as #1283), against
# gemm_cm2 split-K (SHARPLIGHT_NATIVE_F16_NARROW=0). TOKENS="8192 32768" by default.
cd "$(git rev-parse --show-toplevel)"
export PATH=~/.dotnet:$PATH DOTNET_ROOT=~/.dotnet
P=bench/PplBench/bin/Release/net11.0/PplBench
M=${MODEL:-~/models/hfsnap/Qwen3-30B-A3B-NVFP4}
for tokens in ${TOKENS:-8192 32768}; do for run in ${RUNS:-split k0 k2 k4 default}; do
  case $run in
    split) env="SHARPLIGHT_NATIVE_F16_NARROW=0" ;;
    k*) env="SHARPLIGHT_NATIVE_F16_NARROW_KCHUNK=${run#k}" ;;
    default) env="" ;;
  esac
  echo "== tokens $tokens $run ($env)"
  env $env $P $M --text ~/data/wikitext2_test.txt --provider cuda --seq 2048 --chunk 2048 --tokens $tokens 2>&1 | grep -E "sequence|predictions|PPL|ppl"
done; done
