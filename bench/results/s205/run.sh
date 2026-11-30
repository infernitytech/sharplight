#!/bin/bash
# usage: run.sh T out [model]
export PATH=~/.dotnet:$PATH DOTNET_ROOT=~/.dotnet
T=$1; OUT=$2; M=${3:-$HOME/models/gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q8_0.gguf}
DLL=${DLL:-/home/bglueck/.multiclaude/workspaces/sharplight~multi/slot-1/sharplight/samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll}
SHARPLIGHT_CUDA_PROFILE=1 dotnet $DLL "$M" --provider cuda --bench $T --ctx $((T+256)) --batch $T > $OUT 2>&1
grep -i -E "delta_chunk|prefill|pp$T" $OUT | head -12
