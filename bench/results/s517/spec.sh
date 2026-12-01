#!/bin/bash
# benchmarks §287.2 (#517): SpecBench, the default (NEW) against SHARPLIGHT_ALIGNED_LOADS=0 (off). usage: spec.sh <out dir> <rounds, e.g. "0 1 2"> <order, e.g. "off NEW"> "<label>:<method>:<model>" ...
SB=bench/SpecBench/bin/Release/net11.0/SpecBench
OUT=$1; ROUNDS=$2; ORDER=$3; shift 3
mkdir -p $OUT
for r in $ROUNDS; do for v in $ORDER; do for spec in "$@"; do
  IFS=: read -r label method model <<< "$spec"
  t=""; [ $v = off ] && t="--toggle SHARPLIGHT_ALIGNED_LOADS=0"
  $SB $model --provider vulkan --method $method --drafts 0,3 --depths 47 --reps 3 $t > $OUT/$label-$v-r$r.txt 2>&1
done; done; done
