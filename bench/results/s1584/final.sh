#!/bin/bash
# #1584: batch-invariant gate / up pairs, separate products + group (SHARPLIGHT_BATCH_INVARIANT_DUAL=0) vs the dual forms. GPU ms (BatchBench).
cd "$(dirname "$0")/../../.."
export PATH=~/.local/share/dotnetup/dotnet:$PATH DOTNET_ROOT=~/.local/share/dotnetup/dotnet
BB="dotnet bench/BatchBench/bin/Release/net11.0/BatchBench.dll $HOME/models/hf/Qwen3.5-0.8B --provider cuda --slots 64 --ctx 2560 --modes logits"
for r in 1 2; do
for cfg in "off=X=1" "separate=SHARPLIGHT_BATCH_INVARIANT=1 SHARPLIGHT_BATCH_INVARIANT_DUAL=0" "dual=SHARPLIGHT_BATCH_INVARIANT=1"; do
  lab=${cfg%%=*}; envs=${cfg#*=}
  env $envs $BB --sizes 1,4,16,64 2>&1 | grep -E "^\| [0-9]+ \|" | awk -F'|' -v l=$lab -v r=$r '{print l, r, "decode", $2, $5}'
  env $envs $BB --batch 2048 --mixed 0+512x1,0+2048x1 --reps 10 2>&1 | grep "^| 0 " | awk -F'|' -v l=$lab -v r=$r '{print l, r, "prompt", $3, $6}'
done; done
