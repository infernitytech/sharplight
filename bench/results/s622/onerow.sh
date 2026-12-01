#!/bin/bash
# usage: onerow.sh <runs> [threads...]; CodebookMatMulTests.OneRowTime (SHARPLIGHT_BENCH=1) under SHARPLIGHT_CPU_PIN=0|core|cache, interleaved.
export DOTNET_ROOT=$HOME/.dotnet
D=$PWD/tests/Sharplight.Cpu.Tests/bin/Release/net11.0/Sharplight.Cpu.Tests.dll
runs=$1; shift
for r in $(seq 1 $runs); do for t in "$@"; do for p in 0 core cache; do
  SHARPLIGHT_BENCH=1 SHARPLIGHT_CPU_PIN=$p SHARPLIGHT_CPU_THREADS=$t $HOME/.dotnet/dotnet $D -method '*OneRowTime' -showLiveOutput 2>&1 \
    | grep -a ' us' | grep -aE ', (1|4) rows' | sed "s/\x1b\[[0-9;]*m//g; s/^/pin=$p run=$r load=$(cut -d' ' -f1 /proc/loadavg) /"
done; done; done
