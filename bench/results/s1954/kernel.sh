#!/bin/bash
# #1954: the grouped NVFP4 down projection in the harness (harness/: #1953's, NVRTC 13.0, 4 layers of cycled weights, a reader between
# launches; EPIR=1 adds the per-row epilogue form NM_EPI1R), medians of 300 launches, two rounds: #1953's default ("before": F4_EPIROW=0),
# the router weights once per routing tile alone ("epirow"), with the lane columns F4_YT=1 (the new default, "yt1") and F4_YT=2 ("yt2"),
# and form 1 (resident rows, one group of 4 x 2 warps) before / with F4_YT=1, under the harness routing (lognormal σ 0.5, 184 routing tiles),
# ROUTE=balanced (128 full tiles) and DISTINCT=1 (every routing tile its own weights).
# usage (repo root): bench/results/s1954/kernel.sh > bench/results/s1954/kernel.log
H=bench/results/s1954/harness
F2="128 64 2 2 8 1 F4_ARES=1 F4_PP=2 F4_WHINT=1 F4_FSKIP=1 F4_PERSIST=1 F4_EROWS=1"; F1="128 128 4 2 4 1 F4_ARES=1 F4_WHINT=1 F4_FSKIP=1 F4_PERSIST=1 F4_EROWS=1"
$H/build.sh before $F2 F4_EPIROW=0; $H/build.sh epirow $F2 EPIR=1; $H/build.sh yt1 $F2 EPIR=1 F4_YT=1; $H/build.sh yt2 $F2 EPIR=1 F4_YT=2
$H/build.sh before1 $F1 F4_EPIROW=0; $H/build.sh yt1f1 $F1 EPIR=1 F4_YT=1
row() { echo "$1 | $(env "${@:3}" $H/run.sh $2 300 | grep -oE 'nvrtc.*spill stores|gemm median [0-9.]+ us|routing tiles [0-9]+|checksum [0-9a-f]+' | sed 's/nvrtc ptxas *\. *//' | tr '\n' ' ')"; }
for r in 1 2; do
  echo "== round $r"
  for v in before epirow yt1 yt2 before1 yt1f1; do row "$v harness routing" $v X=1; done
  for v in before yt1 yt2; do row "$v balanced" $v ROUTE=balanced; row "$v DISTINCT" $v DISTINCT=1; done
done
