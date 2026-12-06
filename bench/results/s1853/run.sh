#!/bin/bash
# run.sh label — bench/results/s1152/run.sh with the .NET 11 SDK from the environment and the full profile (copy s1152/DinatTimingTests.cs into
# tests/Sharplight.Vision.Tests with ProfileReport(40) -> ProfileReport(400), build Release; output in /tmp/s1853)
cd "$(git rev-parse --show-toplevel)"
O=/tmp/s1853
SHARPLIGHT_BENCH_1152=1 SHARPLIGHT_TEST_PROVIDER=cuda dotnet run --project tests/Sharplight.Vision.Tests -c Release --no-build -- -method "*DinatTimingTests*" -showLiveOutput > $O/raw-$1.txt 2>&1
grep -E "\[1152\]|^ +[0-9.]+ ms|Total|FAIL|natten" $O/raw-$1.txt > $O/out-$1.txt
