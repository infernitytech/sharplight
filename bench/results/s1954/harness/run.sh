#!/bin/bash
# #1953 (as #1426): runs a harness variant with the kernel compiled by the engine's NVRTC (13.0, as the CUDA provider) instead of nvcc's.
cd "$(dirname "$0")"
n=$1; shift
LD_LIBRARY_PATH=$HOME/.nuget/packages/sharplight.cuda.runtime/0.3.3/runtimes/linux-x64/native NVRTC_CFG=out/cfg_$n.h ./out/bin_$n "$@"
