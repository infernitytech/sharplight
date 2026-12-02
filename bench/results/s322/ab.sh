#!/bin/zsh
# Worktrees of the builds to compare (each with samples/Sharplight.Cli built in Release), run interleaved per round.
# usage: ab.sh <rounds> <model.gguf> <dir1> <dir2> ...   (env passes through)
rounds=$1; model=$2; shift 2
for r in $(seq 1 $rounds); do
  for d in "$@"; do
    v=$(dotnet $d/samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll $model --provider metal --ctx 8192 --kv-type q8_0 --batch 512 --bench 512 2>&1 | grep -o 'prefill median of 5: [0-9.]* ms = [0-9.]* tok/s' | awk '{print $8}')
    echo "r$r $(basename $d) $v"
  done
done
