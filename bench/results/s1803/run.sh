#!/bin/bash
# #1803 on the Mac mini: Sharplight CPU int8-qdq files with the SME int8 share (default) against the Accelerate share (#1795 / #1812,
# SHARPLIGHT_CPU_INT8_SME_SHARE=0) and the integer tiles alone (both shares 0), interleaved per cell. Build first:
# dotnet build bench/onnx/OnnxBench -c Release (also builds native/sharplight_cpu). Inputs: bench/s1491/prepare.py's files in ~/models/onnx/s1491.
# Appends JSON lines to $OUT (default ./results.jsonl); ../s1795/table.py-style: engine, load, r.
REPO=$(git rev-parse --show-toplevel)
D=$REPO/bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll
export SHARPLIGHT_ONNX_MODELS=~/models/onnx
OUT=$(cd "$(dirname "${OUT:-results.jsonl}")" && pwd)/$(basename "${OUT:-results.jsonl}")
cd ~/models/onnx/s1491/ref
for model in ${MODELS:-vit-b16 dinov2-l14}; do
 for b in ${BATCHES:-1 8 32}; do
  for form in ${FORMS:-sme acc int}; do
   case $form in
    sme) env=() ;;
    acc) env=(SHARPLIGHT_CPU_INT8_SME_SHARE=0) ;;
    int) env=(SHARPLIGHT_CPU_INT8_SME_SHARE=0 SHARPLIGHT_CPU_INT_GEMM_ACCELERATE_SHARE=0) ;;
   esac
   r=$(env "${env[@]}" dotnet $D $model-int8-qdq.json cpu --batch $b --budget-s ${BUDGET:-12} --min-runs 3 --warmup-s 2 2>&1 | grep '^RESULT' | sed 's/^RESULT //')
   echo "{\"engine\":\"sharplight-$form\",\"load\":\"$(sysctl -n vm.loadavg)\",\"r\":$r}" >> $OUT
  done
 done
done
echo done >> $OUT
