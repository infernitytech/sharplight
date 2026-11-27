#!/bin/bash
# Interleaved single-stream runs: llama.cpp b11177 CUDA 12.8 / Vulkan vs Sharplight Vulkan / CUDA, 3 rounds.
O=$1; mkdir -p $O
CLI=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
Q=~/models/lmstudio-community/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q8_0.gguf
MI=~/models/gguf/Mistral-7B-Instruct-v0.3/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf
for r in 1 2 3; do
 for n in q27 mistral; do
  [ $n = q27 ] && M=$Q || M=$MI
  for b in cuda12 vulkan; do
   L=~/llama-ref/$b/llama-b11177
   LD_LIBRARY_PATH=$L $L/llama-bench -m $M -ngl 99 -fa 1 -p 512 -n 128 -r 3 -o jsonl > $O/llama-${b}_${n}_r$r.jsonl 2>/dev/null
  done
  for p in vulkan cuda; do
   for N in 16 512; do
    echo "[N=$N] $($CLI $M --bench $N --ctx $((N+256)) --batch 512 --provider $p 2>/dev/null | grep -E '^prefill')" >> $O/sl-${p}_${n}_r$r.txt
   done
  done
 done
done
