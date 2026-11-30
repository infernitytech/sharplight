#!/bin/bash
# usage: sweep.sh [provider] ; env MODELS, TS, SEGS, PLANS ("BV,threads"; "0,0" = the lowering's), REPS, RAW. Segment sweep of the SSD state pass.
tiny=~/models/gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q8_0.gguf; m350=~/models/hf/granite-4.0-h-350m
prov=${1:-vulkan}; RAW=${RAW:-/tmp}
for rep in ${REPS:-1 2}; do for mn in ${MODELS:-m350 tiny}; do for t in ${TS:-2048 8192}; do for pl in ${PLANS:-32,128 32,256 16,256}; do for s in ${SEGS:-1 2 3 4}; do
 bv=${pl%,*} th=${pl#*,}
 echo "seg $mn T=$t $prov ${bv}x$((th/32)) S=$s r$rep $(SHARPLIGHT_SSD_SEGMENTS=$s SHARPLIGHT_DELTA_CHUNK_BV=$bv SHARPLIGHT_DELTA_CHUNK_THREADS=$th $(dirname "$0")/run.sh $prov $t $RAW/seg-$mn-$prov-$t-${bv}x$th-$s-$rep.txt ${!mn})"
done; done; done; done; done
