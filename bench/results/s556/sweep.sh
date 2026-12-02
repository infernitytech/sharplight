#!/bin/bash
# #556 (benchmarks §ref s556): state plan sweep on CUDA and Vulkan (segments off): default plan, then forced BV x threads (Vulkan: REG_SPLIT 0 / 1); min of 2 rounds per cell. Uses ../s229/run.sh.
# Set SHARPLIGHT_VK_DEVICES to the discrete GPU. Qwen3.5-0.8B: the HF BF16 checkpoint (same weights as the BF16 gguf of §229 / §256).
R=$(dirname "$0")/../s229/run.sh
tiny=~/models/gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q8_0.gguf; m350=~/models/hf/granite-4.0-h-350m
q08=~/models/hf/Qwen3.5-0.8B; q36=~/models/gguf/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
for rep in 1 2; do for mn in ${MODELS:-m350 tiny q08 q36}; do for t in ${TS:-512 2048 8192}; do for prov in ${PROVS:-cuda vulkan}; do
 echo "$mn T=$t $prov default r$rep $(SHARPLIGHT_SSD_SEGMENTS=0 $R $prov $t ${RAW:-/tmp}/$mn-$prov-$t-def-$rep.txt ${!mn})"
 for pl in "16 256" "32 256" "32 128" "64 256"; do set -- $pl
  [ $1 = 64 ] && { [ $prov = vulkan ] || [ $mn != tiny ]; } && continue
  for r in 0 1; do [ $prov = cuda ] && [ $r = 0 ] && continue
   tag=$1x$(($2/32)); [ $prov = vulkan ] && tag="$tag REG=$r"
   echo "$mn T=$t $prov $tag r$rep $(SHARPLIGHT_SSD_SEGMENTS=0 SHARPLIGHT_DELTA_CHUNK_BV=$1 SHARPLIGHT_DELTA_CHUNK_THREADS=$2 SHARPLIGHT_DELTA_CHUNK_MACROS=REG_SPLIT=$r $R $prov $t ${RAW:-/tmp}/$mn-$prov-$t-$1x$2-$r-$rep.txt ${!mn})"
 done; done; done; done; done; done
