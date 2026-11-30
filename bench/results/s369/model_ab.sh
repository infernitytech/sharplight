#!/bin/bash
# #369: Qwen3-0.6B Q8_0 `--cpu --bench 512` decode profile, by-head (SHARPLIGHT_CPU_ATTENTION_BY_HEAD=1, before #369) against
# by-position tasks, interleaved. usage: model_ab.sh <threads> <cores> <rounds> <outdir> [profile=1|min|0]
cd "$(dirname "$0")/../../.."
model=${MODEL:-$HOME/models/gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf}
cli=samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll
mkdir -p "$4"
for r in $(seq "$3"); do
  for v in 1 0; do
    SHARPLIGHT_CPU_ATTENTION_BY_HEAD=$v SHARPLIGHT_CPU_THREADS=$1 SHARPLIGHT_BENCH_DECODE_RUNS=${DECODE_RUNS:-1} SHARPLIGHT_CPU_PROFILE=${5:-1} \
      taskset -c "$2" dotnet "$cli" "$model" --cpu --bench 512 > "$4/byhead$v-t$1-r$r.log" 2>&1
  done
done
