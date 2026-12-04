#!/bin/bash
# #1137: one BatchBench run with or without spirv-opt (Slang's SPIR-V optimization level), fresh kernel and driver caches.
# Needs bench/results/s1137/spirv-opt.patch applied (SHARPLIGHT_EXP_SPIRV_OPT=<level>), a build with slang-glslang kept and the
# library under the name Slang 2026.22 opens on Linux:
#   git apply bench/results/s1137/spirv-opt.patch
#   dotnet build bench/BatchBench -c Release -p:SharplightKeepSlangGlslang=true
#   N=bench/BatchBench/bin/Release/net11.0/runtimes/linux-x64/native; cp $N/libslang-glslang.so $N/libslang-glslang-2026.22.so
# usage: run.sh <out dir> <tag> <level: none | 1 (Default)> <Vulkan device index> <model> [BatchBench args]
# e.g.   run.sh out q8-opt 1 1 Qwen3-8B-Q4_K_M.gguf --slots 4 --sizes 1,4 --reps 50 --modes greedy --ctx 1024 --profile 4 --profile-mode greedy
#        run.sh out q8pp-base none 1 Qwen3-8B-Q4_K_M.gguf --slots 2 --ctx 4096 --batch 2048 --mixed 0+512,0+2048 --reps 20 --modes greedy
# The .err file starts with the number of dynamic-loader lines naming slang-glslang (0: spirv-opt never ran).
set -u
out=$1; tag=$2; level=$3; device=$4; model=$5; shift 5
here=$(cd "$(dirname "$0")/../../.." && pwd)
mkdir -p "$out"
export SHARPLIGHT_VK_DEVICES=$device SHARPLIGHT_LOAD_TIMING=1
export SHARPLIGHT_COMPILATION_CACHE=$out/cache-$tag
export SHARPLIGHT_VK_PIPELINE_CACHE=off __GL_SHADER_DISK_CACHE=0
rm -rf "$SHARPLIGHT_COMPILATION_CACHE"
if [ "$level" != none ]; then export SHARPLIGHT_EXP_SPIRV_OPT=$level; else unset SHARPLIGHT_EXP_SPIRV_OPT; fi
LD_DEBUG=files "$here/bench/BatchBench/bin/Release/net11.0/BatchBench" "$model" "$@" > "$out/$tag.out" 2> "$out/$tag.raw"
grep -c glslang "$out/$tag.raw" | sed 's/^/glslang ld lines: /' > "$out/$tag.err"
grep -v -E '^ *[0-9]+:' "$out/$tag.raw" >> "$out/$tag.err"
rm -f "$out/$tag.raw"
