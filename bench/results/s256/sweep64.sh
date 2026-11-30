#!/bin/bash
# #490 (benchmarks §256): the CUDA SSD base plan 64 x 8 for granite-4.0-h-tiny (segments off), two rounds
R=$(dirname "$0")/../s229/run.sh; tiny=~/models/gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q8_0.gguf
for rep in 1 2; do for t in 512 2048 8192; do
 echo "tiny T=$t cuda 64x8 r$rep $(SHARPLIGHT_SSD_SEGMENTS=0 SHARPLIGHT_DELTA_CHUNK_BV=64 SHARPLIGHT_DELTA_CHUNK_THREADS=256 $R cuda $t ${RAW:-/tmp}/tiny-$t-64x256-$rep.txt $tiny)"
done; done
