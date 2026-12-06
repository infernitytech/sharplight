#!/bin/bash
# #1953: the grouped NVFP4 down projection in the harness (harness/, NVRTC 13.0), medians of 300 launches over cycled weights, with #1426's
# kernel (F4_EROWS off), #1953's row part alone (F4_EROWS=1 F4_EWS=0) and both parts (F4_EROWS=1: + F4_EWS), forms 2 (default) and 1, under the harness routing (lognormal σ 0.5, 184 routing tiles),
# the padding-free bound (ROUTE=balanced), routing tiles of fewer rows (TILEH), even splits (EVEN) and private weights per tile (DISTINCT).
# usage (repo root): bench/results/s1953/kernel.sh > bench/results/s1953/kernel.log
H=bench/results/s1953/harness
F2="128 64 2 2 8 1 F4_ARES=1 F4_PP=2 F4_WHINT=1 F4_FSKIP=1 F4_PERSIST=1"; F1="128 128 4 2 4 1 F4_ARES=1 F4_WHINT=1 F4_FSKIP=1 F4_PERSIST=1"
$H/build.sh f2 $F2; $H/build.sh r2 $F2 F4_EROWS=1 F4_EWS=0; $H/build.sh e2 $F2 F4_EROWS=1
$H/build.sh f1 $F1; $H/build.sh r1 $F1 F4_EROWS=1 F4_EWS=0; $H/build.sh e1 $F1 F4_EROWS=1
$H/build.sh f2rw $F2 F4_XNORW=1; $H/build.sh e2rw $F2 F4_EROWS=1 F4_XNORW=1
row() { echo "$1 | $(env "${@:3}" $H/run.sh $2 300 | grep -oE 'gemm median [0-9.]+ us|routing tiles [0-9]+|checksum [0-9a-f]+' | tr '\n' ' ')"; }
for r in 1 2; do
  echo "== round $r"
  for v in f2 r2 e2 f1 r1 e1; do row "$v harness routing" $v X=1; done
  for v in f2 r2 e2; do row "$v balanced" $v ROUTE=balanced; done
  for v in f2 e2; do for h in 64 32 16; do row "$v balanced TILEH=$h" $v ROUTE=balanced TILEH=$h; done; done
  for v in f2 e2; do row "$v EVEN=16" $v EVEN=16; row "$v DISTINCT" $v DISTINCT=1; done
  for v in f2rw e2rw; do row "$v no router weight" $v X=1; done
done
