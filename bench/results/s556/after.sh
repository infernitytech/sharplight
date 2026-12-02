#!/bin/bash
# #556: the defaults after the change (Vulkan 16-column register split on Blackwell, prep threshold 3/5 of the compute units), two rounds.
R=$(dirname "$0")/../s229/run.sh
tiny=~/models/gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q8_0.gguf; m350=~/models/hf/granite-4.0-h-350m; q08=~/models/hf/Qwen3.5-0.8B
for rep in 1 2; do
 for mn in m350 q08; do for t in 512 2048 8192; do
  echo "$mn T=$t vulkan default r$rep $(SHARPLIGHT_SSD_SEGMENTS=0 $R vulkan $t ${RAW:-/tmp}/after-$mn-vulkan-$t-$rep.txt ${!mn})"
 done; done
 for mn in m350 tiny; do for t in 1024 2048 8192; do for prov in cuda vulkan; do
  echo "prep $mn T=$t $prov default r$rep $(SHARPLIGHT_SSD_SEGMENTS=0 $R $prov $t ${RAW:-/tmp}/after-prep-$mn-$prov-$t-$rep.txt ${!mn})"
 done; done; done
 for mn in m350 tiny; do for t in 2048 8192; do for prov in cuda vulkan; do
  echo "seg $mn T=$t $prov default r$rep $($R $prov $t ${RAW:-/tmp}/after-seg-$mn-$prov-$t-$rep.txt ${!mn})"
 done; done; done
done
