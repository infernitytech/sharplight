#!/bin/zsh
# #1405: Qwen2.5-0.5B-Instruct Q4_K_M decode on Metal, few-row decode form with one wave of key ranges (GPU cores x 8 workgroups, new
# default) against the configured 1024-workgroup target (SHARPLIGHT_ATTN_DECODE_CFG=1024,128,64: the form of #1005), rounds interleaved,
# and llama.cpp b12774 Metal at the same depths (depth 0 too: its per-token growth to 8,192 bounds its attention time).
# SHARPLIGHT_REPO = this checkout (Release builds of samples/Sharplight.Cli and bench/BatchBench); LB = llama-bench.
CLI=$SHARPLIGHT_REPO/samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll
BB=$SHARPLIGHT_REPO/bench/BatchBench/bin/Release/net11.0/BatchBench.dll
LB=${LB:-~/src/llama.cpp-b12774/build/bin/llama-bench}
QW=${QW:-~/models/gguf/Qwen2.5-0.5B/qwen2.5-0.5b-instruct-q4_k_m.gguf}
Q3=${Q3:-~/models/gguf/Qwen3-0.6B/Qwen3-0.6B-Q4_K_M.gguf}
ROUNDS=${ROUNDS:-2}
OLD=SHARPLIGHT_ATTN_DECODE_CFG=1024,128,64

for r in $(seq $ROUNDS); do
  echo "### round $r load $(sysctl -n vm.loadavg)"
  printf "llama d=0 "
  $LB -m $QW -ngl 99 -fa 1 -p 0 -n 64 -r 3 2>&1 | grep -E "tg64"
  for d in 512 2048 8192; do
    for v in NEW=1 $OLD; do
      printf "single d=%s %s " $d $v
      env $v dotnet $CLI $QW --provider metal --ctx 16384 --bench $d 2>&1 | grep -E "^prefill"
    done
    printf "llama d=%s " $d
    $LB -m $QW -ngl 99 -fa 1 -p 0 -n 64 -d $d -r 3 2>&1 | grep -E "tg64"
  done
  for v in NEW=1 $OLD; do
    printf "qwen3-0.6b d=4096 %s " $v
    env $v dotnet $CLI $Q3 --provider metal --ctx 16384 --bench 4096 2>&1 | grep -E "^prefill"
  done
  for d in 1500 4000; do
    for v in NEW=1 $OLD; do
      echo "batched depth=$d $v"
      env $v dotnet $BB $QW --provider metal --slots 16 --ctx 8192 --depth $d --sizes 1,2,4,8,16 --modes greedy --reps 8 2>&1 | grep "^| [0-9]"
    done
  done
done
