#!/bin/bash
# A/B of the f16 GEMM's tensor copies in the model (#593, docs/benchmarks.md section 270.6): SHARPLIGHT_NATIVE_F16_TMA=0 against the
# default, order off on on off off on on off, one CLI process per pass and length (`--bench N`, prefill median of 5).
# usage: ab.sh <model dir> > ab.txt   env: LENS ("512 2048 8192")
CLI="$(cd "$(dirname "$0")/../../.." && pwd)/samples/Sharplight.Cli/bin/Release/net11.0/sharplight"; M=${1:?model dir}
p=0
for t in 0 1 1 0 0 1 1 0; do p=$((p + 1))
  for n in ${LENS:-512 2048 8192}; do
    SHARPLIGHT_NATIVE_F16_TMA=$t "$CLI" "$M" --bench "$n" --ctx $((n + 256)) --provider cuda 2>&1 | grep -E '^prefill|rror' | sed "s/^/p$p tma=$t N=$n /"
  done
done
