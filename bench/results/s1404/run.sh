#!/bin/bash
# #1404: Qwen2.5 (GQA group of 7) decode attention on the RTX 4090, Vulkan and CUDA: heads per workgroup (SHARPLIGHT_ATTN_DECODE_HPW)
# and split configurations (SHARPLIGHT_ATTN_DECODE_CFG) against the default, like bench/results/s1005/run.sh on Metal.
# SHARPLIGHT_REPO = this checkout (Release builds of samples/Sharplight.Cli and bench/BatchBench); MODEL = the GGUF; PROVIDERS; VARIANTS.
CLI=$SHARPLIGHT_REPO/samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll
BB=$SHARPLIGHT_REPO/bench/BatchBench/bin/Release/net11.0/BatchBench.dll
MODEL=${MODEL:-~/models/gguf/Qwen2.5-0.5B-Instruct/qwen2.5-0.5b-instruct-q4_k_m.gguf}
PROVIDERS=${PROVIDERS:-"vulkan cuda"}
ROUNDS=${ROUNDS:-2}
VARIANTS=${VARIANTS:-"default HPW=1 CFG=1024,512,64 HPW=1,CFG=1024,512,64"}
DEPTHS=${DEPTHS:-"512 2048 8192"}
BDEPTHS=${BDEPTHS:-"256 1500"}
SIZES=${SIZES:-1,4,16,32,64}

envs() {  # variant -> env assignments
  local v=$1 out=()
  [ "$v" = default ] && return
  IFS=';' read -ra parts <<< "${v//,CFG/;CFG}"
  for p in "${parts[@]}"; do out+=("SHARPLIGHT_ATTN_DECODE_$p"); done
  echo "${out[@]}"
}

for r in $(seq $ROUNDS); do
  echo "### round $r load $(cut -d' ' -f1-3 /proc/loadavg)"
  for p in $PROVIDERS; do
    for d in $DEPTHS; do
      for v in $VARIANTS; do
        printf "single %s d=%s %s " $p $d $v
        env $(envs $v) dotnet $CLI $MODEL --provider $p --ctx 16384 --bench $d 2>&1 | grep -E "^prefill" | sed -E 's/.*decode: best [0-9.]+, median ([0-9.]+).*GPU ms\/step: best ([0-9.]+), median ([0-9.]+).*/decode median \1 tok\/s, GPU ms\/step best \2 median \3/'
      done
    done
    for d in $BDEPTHS; do
      for v in $VARIANTS; do
        echo "batched $p depth=$d $v"
        env $(envs $v) dotnet $BB $MODEL --provider $p --slots 64 --ctx 2048 --depth $d --sizes $SIZES --modes greedy --reps 8 2>&1 | grep "^| [0-9]"
      done
    done
  done
done
