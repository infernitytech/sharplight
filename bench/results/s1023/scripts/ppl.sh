#!/bin/bash
# docs/benchmarks.md §330.3 (#1023): PplBench wikitext-2, 4 x 3,072 tokens; chunk 1024 = the prompt kernel, chunk 8 = split-K decode (2 x 3,072).
# usage: ppl.sh   env: M (model dir root), TEXT (wikitext-2 test text)
cd "$(dirname "$0")/../../../.."
M=${M:-$HOME/models/hfsnap}; T=${TEXT:-$HOME/data/wikitext2_test.txt}; O=bench/results/s1023/ppl; mkdir -p $O
P=bench/PplBench/bin/Release/net11.0/PplBench
run() { # name dir kv chunk tokens
  $P $2 --provider cuda --text $T --seq 3072 --chunk $4 --tokens $5 --kv-type $3 > $O/$1_$3_c$4.txt 2>&1; echo "$1 $3 c$4 rc=$? $(grep -o 'PPL [0-9.]*$' $O/$1_$3_c$4.txt | tail -1)"; }
for kv in f16 f8e4m3_b32 q8_0; do run qwen3-8b-fp8 $M/Qwen3-8B-FP8 $kv 1024 12288; done
for kv in f16 f8e4m3_b32; do run qwen3-8b-fp8 $M/Qwen3-8B-FP8 $kv 8 6144; done
for kv in f16 f8e4m3_b32; do run q8nvfp4 $M/Qwen3-8B-FP4 $kv 1024 12288; done
for kv in f16 f8e4m3_b32; do run q8nvfp4 $M/Qwen3-8B-FP4 $kv 8 6144; done
