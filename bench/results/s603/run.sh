#!/usr/bin/env bash
# benchmarks §278 (#603): CUDA graph edges vs barrier batches. Run from anywhere after building bench/onnx/OnnxBench and bench/BatchBench.
# BASE = another build's OnnxBench.dll (e.g. main before #603) for the bit-exactness check.
cd "$(dirname "$0")/../../.."
R=bench/results/s603
S="yolo11n-face:1 yolov8n-seg:1 scrfd-10g:1 fasterrcnn-12-photo:1 maskrcnn-12-photo:1 dpt-hybrid-midas:1 yolov3-12:1 resnet101-duc-12:1 retinanet-9:1"
REF=ref/survey bench/results/s574/exact.sh $BASE $S > $R/exact.txt 2>&1
bench/results/s574/exact.sh $BASE yolov10n:1 >> $R/exact.txt 2>&1
REF=ref/survey ROUNDS=5 bench/results/s589/envab.sh "SHARPLIGHT_CUDA_GRAPH_EDGES=0 -" $S > $R/ab.txt 2>&1
ROUNDS=5 bench/results/s589/envab.sh "SHARPLIGHT_CUDA_GRAPH_EDGES=0 -" yolov10n:1 >> $R/ab.txt 2>&1
python3 $R/summarize.py $R/ab.txt
# LLM decode steps (graphs captured per step shape)
for m in ~/models/gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf ~/models/gguf/Qwen3-8B/Qwen3-8B-Q4_K_M.gguf; do
  SIZES=1,4,16 REPS=100 bench/results/s238/sweep.sh $m "batches:SHARPLIGHT_CUDA_GRAPH_EDGES=0" "edges:SHARPLIGHT_X=1"
done > $R/decode.txt
# placement arms of #597 under graph edges: git apply --exclude=src/Sharplight.Cuda/CudaSegment.cs bench/results/s597/variants.patch, rebuild, then
# REF=ref/survey ROUNDS=5 bench/results/s589/envab.sh "SHARPLIGHT_ARENA_FRESH_ANCESTORS=0 - SHARPLIGHT_ARENA_SETTLED_MODE=direct SHARPLIGHT_ARENA_SETTLED_MODE=direct,fallback" yolo11n-face:1 yolov8n-seg:1 > $R/arena-arms.txt
