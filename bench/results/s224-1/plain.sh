#!/bin/bash
# unprofiled prefills: 100 per process (prefill-gpu-ms.patch on the CLI, DLL=...): GPU ms of the pass and wall; arms in rotated order
export DOTNET_ROOT=~/.local/share/dotnetup/dotnet PATH=~/.local/share/dotnetup/dotnet:$PATH
tiny=~/models/gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q8_0.gguf; m350=~/models/hf/granite-4.0-h-350m
for rep in ${REPS:-1 2 3}; do for mn in ${MODELS:-m350}; do for t in ${TS:-1024 2048 4096 8192}; do
 arms="off on"; [ $((rep % 2)) = 0 ] && arms="on off"
 for b in $arms; do
 o=A=1; [ $b = off ] && o=SHARPLIGHT_SSD_SEGMENTS=0
 echo "$mn T=$t $b r$rep $(env $o dotnet $DLL ${!mn} --provider vulkan --bench $t --ctx $((t+256)) --batch $t 2>&1 | grep -E "^prefill" | grep -oE "prefill GPU.*|best [0-9]+ ms|median of 10[0-9]: [0-9.]+ ms = [0-9.]+ tok/s" | tr '\n' ' ')"
done; done; done; done
