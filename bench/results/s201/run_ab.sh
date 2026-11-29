#!/bin/bash
# §201 (#265): code tier only (driver JIT of the PTX) against code + arch cubins (NVRTC SASS), Qwen3-8B Q4_K_M on CUDA.
# WORK holds code.slm and all.slm, made from the same package with
#   sharplight-convert precompile code.slm --profile cuda:rtx-4090 --tier code
#   sharplight-convert precompile all.slm  --profile cuda:rtx-4090
# Every run starts with an empty per-user artifact store and the driver's JIT cache off, so each load is cold.
set -u
cd "${WORK:?directory with code.slm and all.slm}"
L=${SHARPLIGHT_CLI:?path to the built sharplight CLI}
mkdir -p ab
for r in 1 2 3 4; do
 for v in code all; do
  for n in 512 2048; do
   rm -rf cc; mkdir cc
   SHARPLIGHT_COMPILATION_CACHE=$PWD/cc CUDA_CACHE_DISABLE=1 SHARPLIGHT_LOAD_TIMING=1 /usr/bin/time -f "wall %e s" "$L" $v.slm --provider cuda --no-precompile --bench $n > ab/$v-$n-$r.log 2>&1
  done
  rm -rf cc; mkdir cc
  SHARPLIGHT_COMPILATION_CACHE=$PWD/cc CUDA_CACHE_DISABLE=1 SHARPLIGHT_LOAD_TIMING=1 /usr/bin/time -f "wall %e s" "$L" $v.slm --provider cuda --no-precompile -p "Hello" -n 1 > ab/$v-ttft-$r.log 2>&1
 done
done
