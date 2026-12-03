#!/bin/bash
# benchmarks §351 (#616): greedy logits traces (48 steps, every step's logits) with SHARPLIGHT_MV_XSUM=0 (old) and =1 (new); prints whether
# the two logits files are byte-identical. From the repository root after building samples/Sharplight.Cli; SHARPLIGHT_VK_DEVICES pins the GPU.
# usage: trace.sh <out dir> <label> <model> [extra CLI args, e.g. --exact-q8 true]
CLI=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
O=$1; label=$2; model=$3; shift 3; mkdir -p $O
for v in old new; do
  x=1; [ $v = old ] && x=0
  SHARPLIGHT_TRACE_LOGITS=$O/$label-$v.bin $CLI $model --provider vulkan --trace $O/$label-$v.json -n 48 --chat \
    -p "Explain how a refrigerator works, step by step." --toggle SHARPLIGHT_MV_XSUM=$x "$@" > $O/$label-$v.log 2>&1 || { echo "$label $v FAILED"; tail -5 $O/$label-$v.log; }
done
if cmp -s $O/$label-old.bin $O/$label-new.bin; then echo "$label: logits byte-identical ($(stat -c %s $O/$label-new.bin) bytes)"; else echo "$label: logits DIFFER"; cmp $O/$label-old.bin $O/$label-new.bin | head -1; fi
