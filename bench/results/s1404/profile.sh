#!/bin/bash
# #1404: decode attention kernels per layer (profiled: split kernel + combine, total µs over the 64 decode steps' launches / launches)
# for heads-per-workgroup and split variants. SHARPLIGHT_REPO, MODEL, PROVIDERS, DEPTHS, VARIANTS (env assignments joined with '+').
CLI=$SHARPLIGHT_REPO/samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll
MODEL=${MODEL:-~/models/gguf/Qwen2.5-0.5B-Instruct/qwen2.5-0.5b-instruct-q4_k_m.gguf}
PROVIDERS=${PROVIDERS:-"vulkan cuda"}
DEPTHS=${DEPTHS:-"512 2048 8192"}
VARIANTS=${VARIANTS:-"default SHARPLIGHT_ATTN_DECODE_HPW=1 SHARPLIGHT_ATTN_DECODE_CFG=1024,512,64"}
for p in $PROVIDERS; do
  for d in $DEPTHS; do
    for v in $VARIANTS; do
      e=(); [ "$v" != default ] && IFS='+' read -ra e <<< "$v"
      printf "%s d=%s %s: " $p $d $v
      env "${e[@]}" SHARPLIGHT_VK_PROFILE=1 SHARPLIGHT_CUDA_PROFILE=1 dotnet $CLI $MODEL --provider $p --ctx 16384 --bench $d 2>&1 \
        | grep -E "T=1[,|]" | grep -E "attention" \
        | awk '{ name=""; for (i=9;i<=NF;i++) if ($i !~ /^T=/ && $i !~ /^R=/) name=name" "$i; n=$4; sub(/x$/, "", n); us=$1*1000/n; tot+=us; printf "%s %.1f µs/launch;", name, us } END { printf " total %.1f µs per layer\n", tot }'
    done
  done
done
