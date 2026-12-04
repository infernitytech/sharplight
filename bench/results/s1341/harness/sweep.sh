#!/bin/bash
# #1341: 128 x 128 tiles (main, base_*) against 256 x 128 (F8N_WIDE, w_*) at the Qwen3.8-27B FP8 prompt shapes by rows; sustained µs
# (back-to-back launches at the 300 W cap), NVML energy per launch, cold best µs and the output hash (must match).
# usage: bash shapes.sh base; WIDE=1 bash shapes.sh w -DF8N_WIDE=1; ./sweep.sh > sweep.txt
for T in ${ROWS:-384 512 768 1024 1536 2048 3072 4096}; do
 n=$((3000000 / T))
 for r in ${ROUNDS:-1 2}; do for k in ${SH:-in qkv o dn}; do for c in base w; do
  echo "$k T=$T $c $(SUSN=$n NOCHECK=1 ./${c}_$k $T 5 | tr '\n' ' ')"
 done; done; done
done
