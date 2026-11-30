#!/bin/bash
# #490 (benchmarks §256): state plan sweep on CUDA (segments off): default plan, then forced BV x threads; min of 2 rounds per cell. Uses ../s229/run.sh.
R=$(dirname "$0")/../s229/run.sh
tiny=~/models/gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q8_0.gguf; m350=~/models/hf/granite-4.0-h-350m
q08=~/models/gguf/Qwen3.5-0.8B/Qwen3.5-0.8B-BF16.gguf; q36=~/models/gguf/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
for rep in 1 2; do for mn in ${MODELS:-m350 tiny q08 q36}; do for t in ${TS:-512 2048 8192}; do
 echo "$mn T=$t cuda default r$rep $(SHARPLIGHT_SSD_SEGMENTS=0 $R cuda $t ${RAW:-/tmp}/$mn-$t-def-$rep.txt ${!mn})"
 for pl in "16 256" "32 256" "32 128"; do set -- $pl
  echo "$mn T=$t cuda $1x$(($2/32)) r$rep $(SHARPLIGHT_SSD_SEGMENTS=0 SHARPLIGHT_DELTA_CHUNK_BV=$1 SHARPLIGHT_DELTA_CHUNK_THREADS=$2 $R cuda $t ${RAW:-/tmp}/$mn-$t-$1x$2-$rep.txt ${!mn})"
 done; done; done; done
