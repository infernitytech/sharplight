#!/bin/bash
# §224.1 plain.sh on CUDA (#563): unprofiled prefills, 100 per process (prefill-gpu-ms.patch on the CLI, DLL=...,
# SHARPLIGHT_BENCH_PREFILL_REPEATS=100): GPU ms of the pass (first to last launch, CUDA events) and wall; arms in rotated order
export DOTNET_ROOT=~/.local/share/dotnetup/dotnet PATH=~/.local/share/dotnetup/dotnet:$PATH SHARPLIGHT_BENCH_PREFILL_REPEATS=100
m350=~/models/hf/granite-4.0-h-350m
for rep in ${REPS:-1 2 3}; do for mn in ${MODELS:-m350}; do for t in ${TS:-1024 1536 2048}; do
 arms="off on"; [ $((rep % 2)) = 0 ] && arms="on off"
 for b in $arms; do
 o=A=1; [ $b = off ] && o=SHARPLIGHT_SSD_SEGMENTS=0
 echo "$mn T=$t $b r$rep $(env $o dotnet $DLL ${!mn} --provider cuda --bench $t --ctx $((t+256)) --batch $t 2>&1 | grep -E "^prefill" | grep -oE "prefill GPU.*|best [0-9]+ ms|median of 10[0-9]: [0-9.]+ ms = [0-9.]+ tok/s" | tr '\n' ' ')"
done; done; done; done
