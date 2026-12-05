#!/bin/bash
# ab.sh rounds mixedspec label=ENVS... ; prints GPU min per entry per label per round
rounds=$1; spec=$2; shift 2
cd "$(dirname "$0")/../../.."
export PATH=~/.local/share/dotnetup/dotnet:$PATH DOTNET_ROOT=~/.local/share/dotnetup/dotnet
for r in $(seq $rounds); do
 for cfg in "$@"; do
  lab=${cfg%%=*}; envs=${cfg#*=}
  env SHARPLIGHT_BATCH_INVARIANT=1 $envs dotnet bench/BatchBench/bin/Release/net11.0/BatchBench.dll ~/models/hf/Qwen3.5-0.8B --provider cuda --slots 64 --ctx 2560 --batch 2048 --mixed $spec --reps 10 --modes logits 2>&1 | grep "^| 0 " | awk -F'|' -v l=$lab -v r=$r '{split($6,a,","); split(a[2],g,";"); print l, r, $3, g[1]}'
 done
done
