#!/bin/bash
# benchmarks §277: SpecBench k = 3 with verification rows on the plain compile's kernels (SHARPLIGHT_ROW_INVARIANT=0: FP8 on the skinny GEMM,
# not bit-identical to plain decoding) against the default row-invariant compile. Rounds swap the order.
# usage: bench/results/s508/plain.sh <out dir> "<label>:<model>:<extra SpecBench args>" ...
B=${B:-bench/SpecBench/bin/Release/net11.0/SpecBench}
OUT=$1; shift
for r in $(seq 1 ${ROUNDS:-2}); do
  order="plain inv"; [ $((r % 2)) = 0 ] && order="inv plain"
  for spec in "$@"; do
    IFS=: read -r label model extra <<< "$spec"
    for v in $order; do
      toggle=""; [ $v = plain ] && toggle="--toggle SHARPLIGHT_ROW_INVARIANT=0"
      $B "$model" --provider cuda --drafts 1,3 --depths 47 $extra $toggle > $OUT/cmp-$label-$v-r$r.txt 2>&1
      echo "== r$r $label $v"; grep 'tg median' $OUT/cmp-$label-$v-r$r.txt
    done
  done
done
