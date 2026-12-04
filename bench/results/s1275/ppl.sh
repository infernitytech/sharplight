#!/bin/bash
# #1275: wikitext-2 PPL of Qwen3-30B-A3B-NVFP4 at 2,048- and 512-row steps, routing tile by rule and forced to 32 rows.
M=~/models/hfsnap/Qwen3-30B-A3B-NVFP4; P=bench/PplBench/bin/Release/net11.0/PplBench
ppl() { echo "== ppl $1"; shift; env "$@" timeout 1200 $P $M --text ~/data/wikitext2_test.txt --provider cuda --seq 2048 --chunk $C --tokens 8192 2>&1 | grep -E "predictions"; }
for C in 2048 512; do ppl "chunk $C" X=1; ppl "chunk $C tile 32" SHARPLIGHT_NATIVE_FP4_MOE_TILE=32; done
# which switch moves the 2,048-row PPL (#1275 bisect by toggles)
C=2048; ppl "chunk 2048 NORM_FP4_COPY=0" SHARPLIGHT_NORM_FP4_COPY=0; ppl "chunk 2048 FP4_QSTORE_MIN_ROWS=0" SHARPLIGHT_FP4_QSTORE_MIN_ROWS=0
C=1024; ppl "chunk 1024" X=1
# #1283's narrow f16 form for the router [2048→128] (bisected: 545d47863, the merge of #1283 into main)
C=2048; ppl "chunk 2048 NATIVE_F16_NARROW=0" SHARPLIGHT_NATIVE_F16_NARROW=0; C=512; ppl "chunk 512 NATIVE_F16_NARROW=1" SHARPLIGHT_NATIVE_F16_NARROW=1
