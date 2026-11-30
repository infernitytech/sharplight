#!/bin/bash
tiny=~/models/gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q8_0.gguf; m350=~/models/hf/granite-4.0-h-350m
q36=~/models/gguf/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
for rep in 1 2; do for mn in m350 tiny; do for t in 2048 8192; do for pl in "32 128" "32 256" "16 256"; do set -- $pl; for s in 1 2 3 4; do
echo "seg $mn T=$t cuda $1x$(($2/32)) S=$s r$rep $(SHARPLIGHT_SSD_SEGMENTS=$s SHARPLIGHT_DELTA_CHUNK_BV=$1 SHARPLIGHT_DELTA_CHUNK_THREADS=$2 $(dirname "$0")/run.sh cuda $t ${RAW:-/tmp}/seg-$mn-$t-$1x$2-$s-$rep.txt ${!mn})"
done; done; done; done; done
for rep in 1 2; do for t in 2048 8192; do for prov in vulkan cuda; do for pl in "32 256" "32 128" "16 256"; do set -- $pl; for r in 0 1; do [ $prov = cuda ] && [ $r = 0 ] && continue
echo "q36 T=$t $prov $1x$(($2/32)) REG=$r r$rep $(SHARPLIGHT_DELTA_CHUNK_BV=$1 SHARPLIGHT_DELTA_CHUNK_THREADS=$2 SHARPLIGHT_DELTA_CHUNK_MACROS=REG_SPLIT=$r $(dirname "$0")/run.sh $prov $t ${RAW:-/tmp}/q36-$prov-$t-$1x$2-$r-$rep.txt $q36)"
done; done; done; done; done
for rep in 1 2; do for mn in m350 tiny; do for t in 512 2048 4096 8192; do for prov in vulkan cuda; do for hh in 6 12 24 48; do
echo "prep $mn T=$t $prov heads=$hh r$rep $(SHARPLIGHT_SSD_SEGMENTS=0 SHARPLIGHT_SSD_PREP_HEADS=$hh $(dirname "$0")/run.sh $prov $t ${RAW:-/tmp}/prep-$mn-$prov-$t-$hh-$rep.txt ${!mn})"
done; done; done; done; done
