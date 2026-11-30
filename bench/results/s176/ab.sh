#!/bin/bash
# §176 A/B (#305): BenchTests.EncoderAttentionThroughput / AttentionThroughput of this build and a baseline checkout, interleaved,
# one thread pinned to CORE. usage: ab.sh <base checkout> [rounds]   env: CORE (default 27), ISA (SHARPLIGHT_CPU_ISA, default unset)
BASE=${1:?baseline checkout with tests/Sharplight.Cpu.Tests built in Release}; ROUNDS=${2:-3}; CORE=${CORE:-27}
NEW=$(cd "$(dirname "$0")/../../.." && pwd); DOTNET=${DOTNET:-dotnet}
for r in $(seq 1 $ROUNDS); do
  for b in new base; do
    dir=$NEW; [ $b = base ] && dir=$BASE
    env SHARPLIGHT_BENCH=1 SHARPLIGHT_CPU_THREADS=1 ${ISA:+SHARPLIGHT_CPU_ISA=$ISA} taskset -c $CORE $DOTNET run --project $dir/tests/Sharplight.Cpu.Tests \
      -c Release --no-build -- -method "*EncoderAttentionThroughput*" -method "*BenchTests.AttentionThroughput*" -showLiveOutput 2>&1 \
      | grep -o -E "(EncoderAttention|Attention T=).*" | sed "s/^/$b r$r /"
  done
done
