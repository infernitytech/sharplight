#!/bin/bash
# #1965: the grouped NVFP4 down projection in the harness (harness/: #1954's, NVRTC 13.0, 4 layers of cycled weights, a reader between
# launches), medians of 300 launches, three rounds: #1954's default ("before": F4_RLOADS=0, stages released after their last products)
# and the new default ("early": F4_RLOADS, after their last fragment loads), under the harness routing (lognormal σ 0.5, 184 routing
# tiles), ROUTE=balanced (128 full tiles), ROUTE=shuffled (128 full tiles of random items) and DISTINCT=1 (every routing tile its own weights).
# usage (repo root): bench/results/s1965/kernel.sh > bench/results/s1965/kernel.log
H=bench/results/s1965/harness
F2="128 64 2 2 8 1 F4_ARES=1 F4_PP=2 F4_WHINT=1 F4_FSKIP=1 F4_PERSIST=1 F4_EROWS=1 EPIR=1 F4_YT=2"
$H/build.sh before $F2 F4_RLOADS=0; $H/build.sh early $F2
row() { echo "$1 | $(env "${@:3}" $H/run.sh $2 300 | grep -oE 'nvrtc.*spill stores|gemm median [0-9.]+ us|routing tiles [0-9]+|checksum [0-9a-f]+' | sed 's/nvrtc ptxas *\. *//' | tr '\n' ' ')"; }
for r in 1 2 3; do
  echo "== round $r"
  for v in before early; do
    row "$v harness routing" $v X=1; row "$v balanced" $v ROUTE=balanced; row "$v shuffled" $v ROUTE=shuffled; row "$v DISTINCT" $v DISTINCT=1
  done
done
