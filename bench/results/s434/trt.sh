#!/usr/bin/env bash
# #434: sl-cuda-fast (scaled channels-last conv_cl) vs ORT TensorRT on the four local conv models (usage: trt.sh [out.jsonl]; needs
# ~/venvs/ort with onnxruntime-gpu 1.32, onnx, tensorrt-cu13-libs<11, as bench/results/s213/trt.sh)
cd "$(dirname "$0")/../../.."
export ORT_VENV=~/venvs/ort TRT_LIB=~/venvs/ort/lib/python3.12/site-packages/tensorrt_libs SHARPLIGHT_ONNX_MODELS=~/models/onnx PATH=$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet
source bench/onnx/env.sh
python3 bench/onnx/parity_bench.py run "${1:-bench/results/s434/cuda-fast-trt.jsonl}" --rounds 2 --engines sl-cuda-fast,ort-trt --models resnet50,convnext-tiny,mobilenetv2,yolov10n
