#!/bin/bash
# #1354: Sharplight's side of §346.2's prefill / decode comparison (bench/s234_gate.sh gap, as s1275/vs_vllm.sh; vLLM's numbers from s1275),
# main's kernels ("before") and this branch's defaults ("after"). Needs a fresh samples/Sharplight.Cli build.
export OUT_ROOT=$PWD/bench/results/s1354 MAX_LOAD=16 LIMIT=${LIMIT:-10} M=~/models/hfsnap ENGINES=sharplight
SHARPLIGHT_NATIVE_FP4_MOE_BF16_ROWS=0 SHARPLIGHT_NATIVE_FP4_MOE_TMA_SINGLE=32 MODELS="q30nvfp4=$M/Qwen3-30B-A3B-NVFP4" bench/s234_gate.sh gap gap_before
MODELS="q30nvfp4=$M/Qwen3-30B-A3B-NVFP4" bench/s234_gate.sh gap gap_after
