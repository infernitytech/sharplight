#!/bin/bash
# A/B of main vs issue-424 OnnxBench on CUDA: GPU min / median ms per batch, interleaved.
export SHARPLIGHT_ONNX_MODELS=~/models/onnx
NEW=${NEW:-bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll}
OLD=${OLD:?OnnxBench.dll of the main build}
for m in "$@"; do
  for b in 1 8; do
    for rep in 1 2; do
      for v in old new; do
        dll=$OLD; [ $v = new ] && dll=$NEW
        r=$(timeout 1200 ~/.dotnet/dotnet $dll $m cuda --batch $b 2>&1 | grep RESULT)
        echo "$(basename $m .json) b$b $v rep$rep $(echo "$r" | grep -o '"parityOk":[a-z]*') $(echo "$r" | grep -o '"gpuMinMs":[0-9.]*') $(echo "$r" | grep -o '"gpuMedMs":[0-9.]*')"
      done
    done
  done
done
