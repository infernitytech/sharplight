#!/bin/zsh
# usage: run.sh <label> <method> [ENV=VALUE ...]  — one MiniCPM-o spoken-answer run with token2wav chunk timing, scheduler trace,
# a 1 s vm_stat sampler and the test process's RSS; output in $OUT/<label>.{log,vm,rss}
# BIN=<folder of a Sharplight.TextToSpeech.Tests build> picks the build (old / new cache handling, interleaved).
export DOTNET_ROOT=${DOTNET_ROOT:-"$HOME/Library/Application Support/dotnetup/dotnet"}
label=$1; method=$2; shift 2
OUT=${OUT:-$SHARPLIGHT_SCRATCH/1566}; mkdir -p $OUT
REPO=${REPO:-$(cd "$(dirname $0)/../../.." && pwd)}
vm_stat 1 > $OUT/$label.vm &
vmpid=$!
(
  cd $REPO
  env SHARPLIGHT_TEST_PROVIDER=metal SHARPLIGHT_T2W_TIMING=1 SHARPLIGHT_SCHED_TRACE=1 SHARPLIGHT_PARITY_REPORT=$OUT/$label.report "$@" \
    ${BIN:-tests/Sharplight.TextToSpeech.Tests/bin/Release/net11.0}/Sharplight.TextToSpeech.Tests -method "*MiniCpmoTtsTests.$method" \
    > $OUT/$label.log 2>&1
) &
tpid=$!
start=$(date +%s)
while kill -0 $tpid 2>/dev/null; do
  p=$(pgrep -f "Sharplight.TextToSpeech.Tests -method" | head -1)
  [[ -n $p ]] && echo "$(( $(date +%s) - start )) $(ps -o rss= -p $p) $(sysctl -n vm.swapusage | awk '{print $6}')" >> $OUT/$label.rss
  sleep 1
done
kill $vmpid
date +%T; grep -E "first audio|Passed|Failed|Total" $OUT/$label.report $OUT/$label.log | tail -4
