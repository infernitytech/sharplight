#!/bin/bash
# docs/benchmarks.md section 351 (#1155): BenchTests.ChunkedDeltaRuleMultiSequence with the default, delta_chunk_state (ROWS=0), forced 4 / 8
# warps, each also with f32 cross sums (DCR_COR16=0); two rounds. Run from the repository root after
# `dotnet build tests/Sharplight.Vulkan.Tests -c Release`. main's build gave def.* / r*.*, this branch's default new.*.
{
O=${OUT:-bench/results/s1155/delta_chunk}; mkdir -p $O
for round in 1 2; do
  for cfg in def r0 r4 r8 def_c0 r4_c0 r8_c0; do
    env=()
    case $cfg in r0) env+=(SHARPLIGHT_DELTA_CHUNK_ROWS=0);; r4*) env+=(SHARPLIGHT_DELTA_CHUNK_ROWS=4);; r8*) env+=(SHARPLIGHT_DELTA_CHUNK_ROWS=8);; esac
    [[ $cfg == *_c0 ]] && env+=(SHARPLIGHT_DELTA_CHUNK_MACROS=DCR_COR16=0)
    env "${env[@]}" SHARPLIGHT_BENCH=1 SHARPLIGHT_TEST_PROVIDER=cuda dotnet tests/Sharplight.Vulkan.Tests/bin/Release/net11.0/Sharplight.Vulkan.Tests.dll \
      -method "*BenchTests.ChunkedDeltaRuleMultiSequence" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -a "BENCH\|delta_chunk \|GPU time" > $O/$cfg.$round.txt
  done
done
exit
}
