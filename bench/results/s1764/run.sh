#!/bin/bash
# #1764 matrix on the Mac mini: Sharplight CPU with Accelerate on / off and ORT 1.32 CPU EP (default threads) per file and batch.
# Build first: dotnet build bench/onnx/OnnxBench -c Release. Inputs: bench/s1491/prepare.py's files in ~/models/onnx/s1491.
# ORT_PY = a python with onnxruntime 1.32 (default: python3). Appends JSON lines to $OUT (default ./results.jsonl); table.py prints img/s.
REPO=$(git rev-parse --show-toplevel)
D=$REPO/bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll
export SHARPLIGHT_ONNX_MODELS=~/models/onnx
OUT=$(cd "$(dirname "${OUT:-results.jsonl}")" && pwd)/$(basename "${OUT:-results.jsonl}")
cd ~/models/onnx/s1491/ref
for model in vit-b16 dinov2-l14; do
 for prec in fp32 fp16 int8-qdq int8-dyn; do
  for b in 1 8 32; do
   for acc in 1 0; do
    r=$(SHARPLIGHT_CPU_ACCELERATE=$acc dotnet $D $model-$prec.json cpu --batch $b --budget-s 12 --min-runs 3 --warmup-s 2 2>&1 | grep '^RESULT' | sed 's/^RESULT //')
    echo "{\"engine\":\"sharplight-acc$acc\",\"load\":\"$(sysctl -n vm.loadavg)\",\"r\":$r}" >> $OUT
   done
   r=$(SHARPLIGHT_ONNX_MODELS=~/models/onnx/s1491/.. ${ORT_PY:-python3} -I $REPO/bench/s1491/ort_cell.py $model $prec cpu $b --threads 0 --budget-s 12 --min-runs 3 2>&1 | grep '^RESULT' | sed 's/^RESULT //')
   echo "{\"engine\":\"ort-cpu\",\"load\":\"$(sysctl -n vm.loadavg)\",\"r\":$r}" >> $OUT
  done
 done
done
echo done >> $OUT
