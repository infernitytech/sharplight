#!/bin/bash
# #1812 on the Mac mini: Sharplight CPU int8-qdq files, interleaved per cell:
#   main  = OnnxBench with main's Sharplight.Cpu.dll (static int8 products on DynamicInt8MatMulOp, no Accelerate share)
#   old   = the same with SHARPLIGHT_CPU_STATIC_INT8=0 SHARPLIGHT_CPU_FAKE_QUANT=0 (MatMulOp + #1795's hybrid)
#   new   = this branch (DynamicInt8MatMulOp with the Accelerate share, default 40 %)
# MAIN_DIR / NEW_DIR = OnnxBench output folders (copies of bench/onnx/OnnxBench/bin/Release/net11.0; MAIN_DIR with main's Sharplight.Cpu.dll).
# PREC = file precision (default int8-qdq; int8-dyn for the quantize_dynamic files). Inputs: bench/s1491/prepare.py's files in ~/models/onnx/s1491. Appends JSON lines to $OUT (default ./results.jsonl); table.py prints img/s.
export SHARPLIGHT_ONNX_MODELS=~/models/onnx
OUT=$(cd "$(dirname "${OUT:-results.jsonl}")" && pwd)/$(basename "${OUT:-results.jsonl}")
cd ~/models/onnx/s1491/ref
for model in ${MODELS:-vit-b16 dinov2-l14}; do
 for b in ${BATCHES:-1 8 32}; do
  for engine in ${ENGINES:-main old new}; do
   case $engine in
    main) args=(dotnet "$MAIN_DIR/OnnxBench.dll") ;;
    old) args=(env SHARPLIGHT_CPU_STATIC_INT8=0 SHARPLIGHT_CPU_FAKE_QUANT=0 dotnet "$MAIN_DIR/OnnxBench.dll") ;;
    new) args=(dotnet "$NEW_DIR/OnnxBench.dll") ;;
   esac
   r=$("${args[@]}" $model-${PREC:-int8-qdq}.json cpu --batch $b --budget-s ${BUDGET:-12} --min-runs 3 --warmup-s 2 2>&1 | grep '^RESULT' | sed 's/^RESULT //')
   echo "{\"engine\":\"$engine\",\"load\":\"$(sysctl -n vm.loadavg)\",\"r\":${r:-null}}" >> $OUT
  done
 done
done
echo done >> $OUT
