#!/bin/zsh
# #1005: Qwen2.5-0.5B-Instruct Q4_K_M decode on Metal, few-row decode attention form (new default) against SHARPLIGHT_ATTN_DECODE_FEW=0
# (the form before #1005), rounds interleaved (Apple GPU decode drifts between runs), and llama.cpp b12774 Metal at the same depths.
# SHARPLIGHT_REPO = this checkout (Release builds of samples/Sharplight.Cli and bench/BatchBench); LB = llama-bench.
CLI=$SHARPLIGHT_REPO/samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll
BB=$SHARPLIGHT_REPO/bench/BatchBench/bin/Release/net11.0/BatchBench.dll
LB=${LB:-~/src/llama.cpp-b12774/build/bin/llama-bench}
QW=${QW:-~/models/gguf/Qwen2.5-0.5B/qwen2.5-0.5b-instruct-q4_k_m.gguf}
ROUNDS=${ROUNDS:-2}

for r in $(seq $ROUNDS); do
  echo "### round $r load $(sysctl -n vm.loadavg)"
  for d in 512 2048 8192; do
    for few in 1 0; do
      printf "single d=%s FEW=%s " $d $few
      SHARPLIGHT_ATTN_DECODE_FEW=$few dotnet $CLI $QW --provider metal --ctx 16384 --bench $d 2>&1 | grep -E "^prefill"
    done
    printf "llama d=%s " $d
    $LB -m $QW -ngl 99 -fa 1 -p 0 -n 64 -d $d -r 3 2>&1 | grep -E "tg64"
  done
  for d in 256 1500; do
    for few in 1 0; do
      echo "batched depth=$d FEW=$few"
      SHARPLIGHT_ATTN_DECODE_FEW=$few dotnet $BB $QW --provider metal --slots 64 --ctx 2048 --depth $d --sizes 1,2,4,8,16,32,64 --modes greedy --reps 8 2>&1 | grep "^| [0-9]"
    done
  done
done
