#!/bin/bash
# usage: run.sh label  (from a checkout with DinatTimingTests.cs copied into tests/Sharplight.Vision.Tests and the suite built; Metal provider)
# SHARPLIGHT_BENCH_1281_PROFILE=1 adds a 2-run kernel profile. Process peak RSS (unified memory on Apple silicon) from /usr/bin/time -l.
cd "$(git rev-parse --show-toplevel)"
out=${OUT:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1281}
mkdir -p "$out"
SHARPLIGHT_BENCH_1281=1 SHARPLIGHT_TEST_PROVIDER=metal /usr/bin/time -l dotnet run --project tests/Sharplight.Vision.Tests -c Release --no-build -- \
  -method "*DinatTimingTests*" -showLiveOutput > "$out/raw-$1.txt" 2>&1
grep -E "\[1281\]|^ +[0-9.]+ ms|maximum resident|Total|FAIL|schedule" "$out/raw-$1.txt" > "$out/out-$1.txt"
cat "$out/out-$1.txt"
