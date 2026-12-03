#!/bin/bash
# sustained / best µs of the cp.async decode tiles (planar NVFP4_GS, the tiles the lowering picks on 170 SMs), alternating rounds:
# xs=0 the 8-byte activation scale copies, xs=1 F4_XS16 (16-byte copies of two rows' scales, cp.async.ca).
# usage (from this folder, nvcc 12.8+ on PATH, <tree> in wrap_*.cu replaced): ./xperf.sh > xperf.txt; python3 xsum.py xperf.txt
# xperf.txt was recorded with a third arm: xs=1 there is a 16-byte cp.async.cg form (dropped: dual 32 x 64 tiles +2 %), xs=2 the kept .ca form.
GS=${GS:-1}; ROUNDS=${ROUNDS:-2}
run(){ K=$1 N=$2 dual=$3 T=$4 BM=$5 BN=$6 WM=$7 WN=$8 ST=$9 MINB=${10}
 for xs in 0 1; do NVFLAGS="${NVFLAGS:-} -DF4_TMA=0 -DF4_WP=1 -DF4_XS16=$xs" bash build.sh gp_$xs $K $N $BM $BN $WM $WN $ST $GS $dual $MINB | grep -i "error\|spill [1-9]"; done
 for r in $(seq $ROUNDS); do for xs in 0 1; do
  echo -n "K=$K N=$N dual=$dual T=$T tile=${BM}x${BN}/${WM}x${WN} st=$ST minb=$MINB xs=$xs: "; NOCHECK=1 ./gp_$xs $T 5 | tail -1; done; done; }
. ./shapes.sh
