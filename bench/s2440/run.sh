#!/bin/bash
# #2440 driver: the #1491 matrix's Sharplight GPU cells (two passes), a TensorRT spot check of #1491's competitor cells, and the §98 ONNX
# set (parity_bench, two rounds, with the fp16 TensorRT EP engine), each stage started after the GPU stayed quiet (utilization.gpu
# <= 6 %) for QUIET_S seconds (default 600): fedora-blackwell is also a desktop (browser video, games), and a stage disturbed half-way
# loses its cells to the per-cell gate. usage: bench/s2440/run.sh [stage ...]   stages: pass1 pass2 trtcheck onnx (default: all)
# env: PASS_ROOT (default $SHARPLIGHT_SCRATCH/s2440), ORT_VENV / TRT_LIB (bench/onnx/env.sh; default the #1491 venv ~/venvs/vitbench
# with onnxruntime-gpu 1.32.0 + tensorrt-cu13 10.16.1.11), SHARPLIGHT_ONNX_MODELS (~/models/onnx)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$HERE/../.."
export SHARPLIGHT_SCRATCH=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}
PASS_ROOT=${PASS_ROOT:-$SHARPLIGHT_SCRATCH/s2440}
QUIET_S=${QUIET_S:-600}
HOST=$(hostname -s)
GPU=${CUDA_VISIBLE_DEVICES:-0}
GPU=${GPU%%,*}

wait_idle() {
  local quiet=0
  echo "$(date +%T) waiting for ${QUIET_S} s of a quiet GPU before $1"
  while [ "$quiet" -lt "$QUIET_S" ]; do
    u=$(nvidia-smi -i "$GPU" --query-gpu=utilization.gpu --format=csv,noheader,nounits 2> /dev/null || echo 100)
    if [ "${u:-100}" -le 6 ]; then quiet=$((quiet + 5)); else quiet=0; fi
    sleep 5
  done
  echo "$(date +%T) quiet, starting $1"
}

for stage in ${*:-pass1 pass2 trtcheck onnx}; do
  wait_idle "$stage"
  case $stage in
    pass*)
      PASS_ROOT=$PASS_ROOT MATRIX_ARGS="--engines sharplight-cuda,sharplight-vulkan" "$REPO/bench/s1491/run.sh" "$stage" ;;
    trtcheck)
      PASS_ROOT=$PASS_ROOT MATRIX_ARGS="--engines tensorrt --precisions fp32,fp16,int8-qdq" "$REPO/bench/s1491/run.sh" trtcheck ;;
    onnx)
      mkdir -p "$PASS_ROOT/onnx"
      (
        export ORT_VENV=${ORT_VENV:-$HOME/venvs/vitbench}
        export TRT_LIB=${TRT_LIB:-$(echo "$ORT_VENV"/lib/python3*/site-packages/tensorrt_libs)}
        export ORT_TRT_CACHE=$PASS_ROOT/onnx/trt-cache
        . "$REPO/bench/onnx/env.sh"
        export SHARPLIGHT_ONNX_MODELS=${SHARPLIGHT_ONNX_MODELS:-$HOME/models/onnx} BENCH_GPU_GATE=1
        python3 "$REPO/bench/onnx/parity_bench.py" run "$PASS_ROOT/onnx/$HOST.jsonl" --rounds 2 \
          --engines sl-cuda,sl-cuda-fast,sl-vulkan-fast,ort-cuda,ort-trt,ort-trt-fp16
      ) 2>&1 | tee -a "$PASS_ROOT/onnx/$HOST.log" ;;
    *) echo "unknown stage $stage"; exit 1 ;;
  esac
done
echo "$(date +%T) all stages done"
