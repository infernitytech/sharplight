#!/bin/bash
# #2440 driver: the #1491 matrix's Sharplight GPU cells (two passes), a TensorRT spot check of #1491's competitor cells, and the §98 ONNX
# set (parity_bench, two rounds, with the fp16 TensorRT EP engine), each stage started after the GPU stayed free of real load (utilization.gpu
# <= 20 %; the cells' own gate is 6 %) for QUIET_S seconds (default 600): fedora-blackwell is also a desktop (browser video, games), and a stage disturbed half-way
# loses its cells to the per-cell gate. usage: bench/s2440/run.sh [stage ...]   stages: pass1 pass2 trtcheck onnx onnx2 (default: all)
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
    # a desktop's short spikes (compositor, browser) don't reset the wait, real load does (a game, another job); the cells keep the 6 % gate
    if [ "${u:-100}" -le 20 ]; then quiet=$((quiet + 5)); else quiet=0; fi
    sleep 5
  done
  echo "$(date +%T) quiet, starting $1"
}

for stage in ${*:-pass1 pass2 trtcheck onnx onnx2}; do
  wait_idle "$stage"
  case $stage in
    pass*)
      PASS_ROOT=$PASS_ROOT MATRIX_ARGS="--engines sharplight-cuda,sharplight-vulkan" "$REPO/bench/s1491/run.sh" "$stage" ;;
    trtcheck)
      PASS_ROOT=$PASS_ROOT MATRIX_ARGS="--engines tensorrt --precisions fp32,fp16,int8-qdq" "$REPO/bench/s1491/run.sh" pass-trtcheck ;;
    onnx)
      mkdir -p "$PASS_ROOT/onnx"
      (
        export ORT_VENV=${ORT_VENV:-$HOME/venvs/vitbench}
        export TRT_LIB=${TRT_LIB:-$(echo "$ORT_VENV"/lib/python3*/site-packages/tensorrt_libs)}
        export ORT_TRT_CACHE=$PASS_ROOT/onnx/trt-cache
        export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
        . "$REPO/bench/onnx/env.sh"
        export SHARPLIGHT_ONNX_MODELS=${SHARPLIGHT_ONNX_MODELS:-$HOME/models/onnx} BENCH_GPU_GATE=1
        python3 "$REPO/bench/onnx/parity_bench.py" run "$PASS_ROOT/onnx/$HOST.jsonl" --rounds 2 \
          --engines sl-cuda,sl-cuda-fast,sl-vulkan-fast,ort-cuda,ort-trt,ort-trt-fp16
      ) 2>&1 | tee -a "$PASS_ROOT/onnx/$HOST.log" ;;
    onnx2)
      # second §98 run (#2440): Sharplight's reduced-precision engines (f16 products of the fp32 files, TensorRT fp16's class) on every
      # model, and the TensorRT EP again with one engine cache per batch size (onnx's shared cache let batch 8 widen batch 1's engine)
      # on the models it can build
      mkdir -p "$PASS_ROOT/onnx"
      (
        export ORT_VENV=${ORT_VENV:-$HOME/venvs/vitbench}
        export TRT_LIB=${TRT_LIB:-$(echo "$ORT_VENV"/lib/python3*/site-packages/tensorrt_libs)}
        export ORT_TRT_CACHE=$PASS_ROOT/onnx/trt-cache-2
        export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
        . "$REPO/bench/onnx/env.sh"
        export SHARPLIGHT_ONNX_MODELS=${SHARPLIGHT_ONNX_MODELS:-$HOME/models/onnx} BENCH_GPU_GATE=1
        python3 "$REPO/bench/onnx/parity_bench.py" run "$PASS_ROOT/onnx/$HOST-2.jsonl" --rounds 2 --engines sl-cuda-rp,sl-vulkan-rp
        trt_models=$(python3 -c "import sys; sys.path.insert(0, '$REPO/bench/onnx'); import parity_bench as p; \
print(','.join(m for m in p.MODELS if 'MatMulNBits' not in m and 'GQA' not in m and 'rcnn' not in m))")
        python3 "$REPO/bench/onnx/parity_bench.py" run "$PASS_ROOT/onnx/$HOST-2.jsonl" --rounds 2 --engines ort-trt,ort-trt-fp16 \
          --models "$trt_models"
      ) 2>&1 | tee -a "$PASS_ROOT/onnx/$HOST-2.log" ;;
    *) echo "unknown stage $stage"; exit 1 ;;
  esac
done
echo "$(date +%T) all stages done"
