#!/bin/bash
# #60 / benchmarks §214: multi-output q / k / v matvec with bias rows, A/B with SHARPLIGHT_MULTI_MATVEC=0 (CUDA).
# usage: bench/results/s214/run.sh <out dir>; models under ~/models (Qwen2.5-7B-Instruct Q8_0 GGUF, Qwen2.5-1.5B-Instruct bf16).
set -u
out=${1:-bench/results/s214}
cli="dotnet samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll"
bb=bench/BatchBench/bin/Release/net11.0/BatchBench
declare -A models=([q7]=$HOME/models/gguf/Qwen2.5-7B-Instruct/Qwen2.5-7B-Instruct-Q8_0.gguf [q15]=$HOME/models/hfsnap/Qwen2.5-1.5B-Instruct)
for name in q7 q15; do
  m=${models[$name]}
  for pair in 1 2 3; do
    for mm in 1 0; do
      SHARPLIGHT_MULTI_MATVEC=$mm $cli "$m" --bench 64 > "$out/cli_${name}_mm${mm}_$pair.txt" 2>&1
      SHARPLIGHT_MULTI_MATVEC=$mm $bb "$m" --provider cuda --slots 2 --ctx 1024 --depth 256 --sizes 1 --modes greedy --reps 300 \
        > "$out/bb_${name}_mm${mm}_$pair.txt" 2>&1
      SHARPLIGHT_CUDA_CONCURRENT=0 SHARPLIGHT_MULTI_MATVEC=$mm $bb "$m" --provider cuda --slots 2 --ctx 1024 --depth 256 --sizes 1 --modes greedy \
        --reps 300 > "$out/bbserial_${name}_mm${mm}_$pair.txt" 2>&1
    done
  done
  for mm in 1 0; do
    SHARPLIGHT_CUDA_PROFILE=1 SHARPLIGHT_MULTI_MATVEC=$mm $cli "$m" --bench 64 > "$out/prof_${name}_mm${mm}.txt" 2>&1
  done
done
