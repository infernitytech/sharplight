#!/bin/bash
# #1308: Qwen3-30B-A3B-NVFP4 wikitext-2 PPL with the router ([2048 -> 128] f16) on the narrow form of the hand-written f16 GEMM (#1283,
# default at 2,048-row steps) vs gemm_cm2 split-K (SHARPLIGHT_NATIVE_F16_NARROW=0), at 8,192 and 32,768 tokens, and the CPU reference.
# The perturbation runs of benchmarks §388 (router logits x (1 +- 1e-6) in the narrow form's store) used a temporary DBG_EPS edit of
# gemm_f16_native.cu that is not part of the tree.
cd "$(git rev-parse --show-toplevel)"
export PATH=~/.dotnet:$PATH DOTNET_ROOT=~/.dotnet
P=bench/PplBench/bin/Release/net11.0/PplBench
M=~/models/hfsnap/Qwen3-30B-A3B-NVFP4
for tokens in 8192 32768; do for narrow in 0 1; do
  echo "== tokens $tokens narrow $narrow"
  SHARPLIGHT_NATIVE_F16_NARROW=$narrow $P $M --text ~/data/wikitext2_test.txt --provider cuda --seq 2048 --chunk 2048 --tokens $tokens 2>&1 | grep -E "sequence|predictions"
done; done
echo "== cpu tokens 8192"
$P $M --text ~/data/wikitext2_test.txt --provider cpu --seq 2048 --chunk 2048 --tokens 8192 2>&1 | grep -E "sequence|predictions"
