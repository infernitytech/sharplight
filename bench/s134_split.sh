#!/bin/bash
# Section 134: FLA-style split form of the chunked delta rule (issue #115) against the fused sequential pass of section 18, on
# Qwen3.8-27B. Needs a build of the branch with the split kernels (bench/results/s134/split-form.patch applied), which switch on
# with SHARPLIGHT_DELTA_CHUNK_SPLIT=1.
#   FP8=<dir of Qwen3.8-27B-FP8> Q8=<Qwen3.8-27B-Q8_0.gguf> bench/s134_split.sh [profile|prefill] [vulkan|cuda]
SL=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
declare -A M=([fp8]=${FP8:?set FP8} [q8]=${Q8:?set Q8})
what=${1:-profile}
prov=${2:-vulkan}
popt=""; [ "$prov" = cuda ] && popt="--provider cuda"
prof="SHARPLIGHT_VK_PROFILE=1"; [ "$prov" = cuda ] && prof="SHARPLIGHT_CUDA_PROFILE=1"
case $what in
  profile)
    for t in 512 2048 8192; do for parts in 2 1; do for sp in 0 1; do
      echo "== fp8 $prov pp$t parts=$parts split=$sp"
      env SHARPLIGHT_DELTA_CHUNK_PARTS=$parts SHARPLIGHT_DELTA_CHUNK_SPLIT=$sp $prof $SL ${M[fp8]} $popt --bench $t --ctx $((t + 256)) --batch $t 2>&1 \
        | awk '/prefill T=/{p=1} /decode x/{p=0} p' | grep -E "GPU time|delta_chunk"
    done; done; done ;;
  prefill)
    for q in fp8 q8; do for t in 512 2048 8192; do for sp in 0 1; do
      r=$(env SHARPLIGHT_DELTA_CHUNK_SPLIT=$sp $SL ${M[$q]} $popt --bench $t --ctx $((t + 256)) --batch $t 2>&1 | grep '^prefill')
      echo "$q $prov pp$t split=$sp | $r"
    done; done; done ;;
esac
