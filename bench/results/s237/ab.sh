#!/bin/bash
# §237 A/B (#331): BenchTests.EncoderAttentionThroughput / AttentionThroughput / PackedAttentionThroughput of a baseline checkout ("base") and this build
# with one lane group ("one"), two ("two") and the default choice ("auto"), interleaved, pinned to CORES.
# usage: ab.sh <base checkout> [rounds]   env: CORES (default 15), THREADS (default 1), ISA, VARIANTS, METHODS
BASE=${1:?baseline checkout with tests/Sharplight.Cpu.Tests built in Release}; ROUNDS=${2:-3}; CORES=${CORES:-15}
NEW=$(cd "$(dirname "$0")/../../.." && pwd); DOTNET=${DOTNET:-dotnet}
for r in $(seq 1 $ROUNDS); do
  for b in ${VARIANTS:-base one two auto}; do
    dir=$NEW; g=0; case $b in base) dir=$BASE;; one) g=1;; two) g=2;; esac
    env SHARPLIGHT_BENCH=1 SHARPLIGHT_CPU_THREADS=${THREADS:-1} SHARPLIGHT_CPU_ATTENTION_LANE_GROUPS=$g ${ISA:+SHARPLIGHT_CPU_ISA=$ISA} taskset -c $CORES \
      $DOTNET $dir/tests/Sharplight.Cpu.Tests/bin/Release/net11.0/Sharplight.Cpu.Tests.dll \
      ${METHODS:--method "*EncoderAttentionThroughput*" -method "*BenchTests.AttentionThroughput" -method "*PackedAttentionThroughput*"} -showLiveOutput 2>&1 \
      | grep -o -E "(Encoder|Packed)?Attention (T=|rows=).*" | sed "s/^/$b r$r /"
  done
done
