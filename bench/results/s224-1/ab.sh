#!/bin/bash
# segments off (main's Vulkan behaviour) against the default, alternated; env REPS, RAW, PROV
tiny=~/models/gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q8_0.gguf; m350=~/models/hf/granite-4.0-h-350m
for rep in ${REPS:-1 2}; do for mn in m350 tiny; do for t in 512 1024 2048 4096 8192; do for b in off on; do
 o=; [ $b = off ] && o=SHARPLIGHT_SSD_SEGMENTS=0
 echo "$mn T=$t $b r$rep $(env $o $(dirname "$0")/run.sh ${PROV:-vulkan} $t ${RAW:-/tmp}/ab-$mn-$t-$b-$rep.txt ${!mn})"
done; done; done; done
