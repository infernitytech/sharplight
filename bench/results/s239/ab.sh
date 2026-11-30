#!/bin/bash
# A/B of DeviceInfo.ConcurrentWorkgroups on Vulkan: derived (unset) vs the old value ($OLD: 0 on discrete GPUs, 64 on integrated
# ones), interleaved, $REPS repetitions. "nomatrix" disables the tensor cores so that the SIMT tilings that read the hint run.
# usage: SHARPLIGHT_VK_DEVICES=<index> [OLD=0] [REPS=2] [MODELS=...] [MODES=...] ab.sh > ab.txt
export SHARPLIGHT_ONNX_MODELS=${SHARPLIGHT_ONNX_MODELS:-~/models/onnx}
B=$(git rev-parse --show-toplevel)/bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll
REF=$SHARPLIGHT_ONNX_MODELS/ref
MODELS=${MODELS:-resnet50-v1-12 mobilenetv2-12 vit-base-patch16-224 yolov10n survey/bert-base-uncased.model survey/depth-anything-v2-base survey/densenet-9}
for rep in $(seq ${REPS:-2}); do
for m in $MODELS; do
 for mode in ${MODES:-strict nosplit fast nomatrix}; do
  flags=; unset SHARPLIGHT_DISABLE_FEATURES
  case $mode in nosplit) flags=--no-split-f16;; fast) flags=--fast-precision;; nomatrix) export SHARPLIGHT_DISABLE_FEATURES=matrix_f16,matrix_f16_8x8,matrix_workgroup,matrix_int8,matrix_bf16,matrix_fp8;; esac
  for b in ${BATCHES:-1 8}; do
   # A cold first run leaves the GPU in P5 while it compiles (3x slower timestamps at b1): warm both arms up, untimed, and
   # swap their order every repetition.
   order="derived old"; [ $((rep % 2)) = 0 ] && order="old derived"
   for cw in $([ $rep = 1 ] && echo warm-derived warm-old) $order; do
    if [ ${cw#warm-} = old ]; then export SHARPLIGHT_CONCURRENT_WORKGROUPS=${OLD:-0}; else unset SHARPLIGHT_CONCURRENT_WORKGROUPS; fi
    r=$(timeout 600 dotnet $B $REF/$m.json vulkan --batch $b --runs ${RUNS:-300} --budget-s 4 $flags 2>&1 | grep RESULT | python3 -c "import sys,json;d=json.loads(sys.stdin.read()[7:]);print(d.get('gpuMinMs'),d.get('medMs'),d.get('parityOk'))" 2>/dev/null || echo failed)
    [ $cw = ${cw#warm-} ] && echo "$rep $(basename $m) b$b $mode cw=$cw $r"
   done
  done
 done
done; done
