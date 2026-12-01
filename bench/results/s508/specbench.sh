#!/bin/bash
# benchmarks §277 (#508): SpecBench k = 0/1/3 on CUDA, SHARPLIGHT_MV_XSUM=0 ("old") against the default ("new") of one build, interleaved;
# the order of the two swaps every round. Run from the repository root after building bench/SpecBench.
# usage: ROUNDS=4 bench/results/s508/specbench.sh <out dir> "<label>:<model>:<extra SpecBench args>" ...
B=${B:-bench/SpecBench/bin/Release/net11.0/SpecBench}
OUT=$1; shift
for r in $(seq 1 ${ROUNDS:-4}); do
  order="old new"; [ $((r % 2)) = 0 ] && order="new old"
  for spec in "$@"; do
    IFS=: read -r label model extra <<< "$spec"
    for v in $order; do
      toggle=""; [ $v = old ] && toggle="--toggle SHARPLIGHT_MV_XSUM=0"
      nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,clocks.sm,power.draw --format=csv,noheader -l 2 > $OUT/smi-$label-$v-r$r.csv & smi=$!
      $B "$model" --provider cuda --drafts 0,1,3 --depths 47 $extra $toggle > $OUT/$label-$v-r$r.txt 2>&1
      kill $smi
      echo "== r$r $label $v"; grep 'tg median' $OUT/$label-$v-r$r.txt
    done
  done
done
