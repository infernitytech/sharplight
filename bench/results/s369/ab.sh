#!/bin/bash
# usage: ab.sh <threads> <cores> <rounds>
cd ~/.multiclaude/workspaces/sharplight~multi/slot-1/sharplight
eval "$(~/.dotnetup/dotnetup env script --shell bash --dotnet --dotnetup)" 2>/dev/null
for r in $(seq $3); do for v in 1 0; do
SHARPLIGHT_CPU_ATTENTION_BY_HEAD=$v SHARPLIGHT_BENCH=1 SHARPLIGHT_CPU_THREADS=$1 taskset -c $2 dotnet run --project tests/Sharplight.Cpu.Tests -c Release --no-build -- -method "*AttentionThroughputLayers" -method "*AttentionThroughput" -showLiveOutput 2>&1 | grep "Attention T=1 " | sed "s/\x1b\[0m//; s/^/byhead=$v /"
done; done
