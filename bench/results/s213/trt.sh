#!/usr/bin/env bash
# #70: sl-cuda-fast vs ORT TensorRT / CUDA EP on the four local conv models (usage: trt.sh [out.jsonl]; needs ~/venvs/ort with onnxruntime-gpu 1.32, onnx, tensorrt-cu13-libs<11)
cd "$(dirname "$0")/../../.."
export ORT_VENV=~/venvs/ort TRT_LIB=~/venvs/ort/lib/python3.12/site-packages/tensorrt_libs SHARPLIGHT_ONNX_MODELS=~/models/onnx PATH=$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet 
source bench/onnx/env.sh
python3 bench/onnx/parity_bench.py run "${1:-bench/results/s213/cuda-fast-trt.jsonl}" --rounds 2 --engines sl-cuda-fast,ort-trt,ort-cuda --models resnet50,convnext-tiny,mobilenetv2,yolov10n
