#!/bin/bash
# state plan sweep: provider model T plan (BV threads) REG_SPLIT; segments off; min of 2 runs per cell
tiny=~/models/gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q8_0.gguf; m350=~/models/hf/granite-4.0-h-350m
q08=~/models/gguf/Qwen3.5-0.8B/Qwen3.5-0.8B-BF16.gguf; q36=~/models/gguf/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
for rep in 1 2; do for mn in ${MODELS:-tiny m350 q08 q36}; do for t in 512 2048 4096 8192; do for prov in vulkan cuda; do
 for pl in "64 256" "32 256" "32 128" "16 256" "16 128"; do set -- $pl
  for r in 0 1; do [ $prov = cuda ] && [ $r = 0 ] && continue; [ $prov = vulkan ] && [ $1 = 64 ] && continue
   echo "$mn T=$t $prov $1x$(($2/32)) REG=$r r$rep $(SHARPLIGHT_SSD_SEGMENTS=0 SHARPLIGHT_DELTA_CHUNK_BV=$1 SHARPLIGHT_DELTA_CHUNK_THREADS=$2 SHARPLIGHT_DELTA_CHUNK_MACROS=REG_SPLIT=$r $(dirname "$0")/run.sh $prov $t ${RAW:-/tmp}/$mn-$prov-$t-$1x$2-$r-$rep.txt ${!mn})"
  done; done; done; done; done; done
