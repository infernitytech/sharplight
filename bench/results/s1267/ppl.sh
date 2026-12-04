#!/bin/bash
# #1267: Qwen3-30B-A3B-NVFP4 wikitext-2 PPL with the expert stacks planar (default) vs blocks (SHARPLIGHT_FP4_PLANAR=0), at prompt steps of
# 2048 / 512 / 64 rows (routing tiles 128 / 32 / 16). The same NLL to every printed digit is expected (the same products in the same order).
cd "$(git rev-parse --show-toplevel)"
export PATH=~/.dotnet:$PATH DOTNET_ROOT=~/.dotnet
P=bench/PplBench/bin/Release/net11.0/PplBench
M=~/models/hfsnap/Qwen3-30B-A3B-NVFP4
for chunk in 2048 512 64; do for planar in 1 0; do
  echo "== chunk $chunk planar $planar"
  SHARPLIGHT_FP4_PLANAR=$planar timeout 1800 $P $M --text ~/data/wikitext2_test.txt --provider cuda --seq 2048 --chunk $chunk --tokens 8192 2>&1 | grep -E "predictions"
done; done
