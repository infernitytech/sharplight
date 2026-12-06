#!/bin/bash
# #1795 on the Mac mini: Sharplight CPU int8-qdq files with the integer GEMM alone (SHARE=0) and beside Accelerate (default 40 %),
# interleaved per cell. Build first: dotnet build bench/onnx/OnnxBench -c Release. Inputs: bench/s1491/prepare.py's files in
# ~/models/onnx/s1491. ORT_PY = a python with onnxruntime 1.32 adds ORT CPU EP cells (default threads). Appends JSON lines to $OUT (default ./results.jsonl); table.py prints img/s.
REPO=$(git rev-parse --show-toplevel)
D=$REPO/bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll
export SHARPLIGHT_ONNX_MODELS=~/models/onnx
OUT=$(cd "$(dirname "${OUT:-results.jsonl}")" && pwd)/$(basename "${OUT:-results.jsonl}")
cd ~/models/onnx/s1491/ref
for model in ${MODELS:-vit-b16 dinov2-l14}; do
 for prec in ${PRECS:-int8-qdq}; do
  for b in ${BATCHES:-1 8 32}; do
   for share in ${SHARES:-0 40}; do
    r=$(SHARPLIGHT_CPU_INT_GEMM_ACCELERATE_SHARE=$share dotnet $D $model-$prec.json cpu --batch $b --budget-s ${BUDGET:-12} --min-runs 3 --warmup-s 2 2>&1 | grep '^RESULT' | sed 's/^RESULT //')
    echo "{\"engine\":\"sharplight-share$share\",\"load\":\"$(sysctl -n vm.loadavg)\",\"r\":$r}" >> $OUT
   done
   if [ -n "$ORT_PY" ]; then
    r=$(SHARPLIGHT_ONNX_MODELS=~/models/onnx/s1491/.. $ORT_PY -I $REPO/bench/s1491/ort_cell.py $model $prec cpu $b --threads 0 --budget-s ${BUDGET:-12} --min-runs 3 2>&1 | grep '^RESULT' | sed 's/^RESULT //')
    echo "{\"engine\":\"ort-cpu\",\"load\":\"$(sysctl -n vm.loadavg)\",\"r\":$r}" >> $OUT
   fi
  done
 done
done
echo done >> $OUT
