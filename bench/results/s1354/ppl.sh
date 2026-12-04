#!/bin/bash
# #1354: wikitext-2 PPL of Qwen3-30B-A3B-NVFP4 (as s1275/ppl.sh) with the down projection's per-item rows as bf16 (default) and f32.
M=~/models/hfsnap/Qwen3-30B-A3B-NVFP4; P=bench/PplBench/bin/Release/net11.0/PplBench
ppl() { echo "== ppl $1"; shift; env "$@" timeout 1200 $P $M --text ~/data/wikitext2_test.txt --provider cuda --seq 2048 --chunk $C --tokens ${TOKENS:-8192} 2>&1 | grep -E "predictions"; }
for C in 2048 512 64; do ppl "chunk $C bf16 rows" X=1; ppl "chunk $C f32 rows" SHARPLIGHT_NATIVE_FP4_MOE_BF16_ROWS=0; done
