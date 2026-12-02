#!/bin/bash
# #556: segments: the default choice, then S = 1..4 for 32 x 4 / 32 x 8 / 16 x 8 (CUDA and Vulkan); then prep heads per workgroup (segments off). Two rounds.
R=$(dirname "$0")/../s229/run.sh
tiny=~/models/gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q8_0.gguf; m350=~/models/hf/granite-4.0-h-350m
for rep in 1 2; do for mn in m350 tiny; do for t in 2048 8192; do for prov in ${PROVS:-cuda vulkan}; do
 echo "seg $mn T=$t $prov default r$rep $($R $prov $t ${RAW:-/tmp}/seg-$mn-$prov-$t-def-$rep.txt ${!mn})"
 for pl in "32 128" "32 256" "16 256"; do set -- $pl; for s in 1 2 3 4; do
  echo "seg $mn T=$t $prov $1x$(($2/32)) S=$s r$rep $(SHARPLIGHT_SSD_SEGMENTS=$s SHARPLIGHT_DELTA_CHUNK_BV=$1 SHARPLIGHT_DELTA_CHUNK_THREADS=$2 $R $prov $t ${RAW:-/tmp}/seg-$mn-$prov-$t-$1x$2-$s-$rep.txt ${!mn})"
 done; done; done; done; done; done
for rep in 1 2; do for mn in m350 tiny; do for t in 1024 2048 8192; do for prov in ${PROVS:-cuda vulkan}; do
 echo "prep $mn T=$t $prov default r$rep $(SHARPLIGHT_SSD_SEGMENTS=0 $R $prov $t ${RAW:-/tmp}/prep-$mn-$prov-$t-def-$rep.txt ${!mn})"
 for hh in 6 12 24 48; do
  echo "prep $mn T=$t $prov heads=$hh r$rep $(SHARPLIGHT_SSD_SEGMENTS=0 SHARPLIGHT_SSD_PREP_HEADS=$hh $R $prov $t ${RAW:-/tmp}/prep-$mn-$prov-$t-$hh-$rep.txt ${!mn})"
 done; done; done; done; done
