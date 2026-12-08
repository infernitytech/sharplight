#!/bin/bash
# #1953: Qwen3-30B-A3B-NVFP4 logits (2 wikitext-2 sequences of 2,048 tokens, 2,048-row steps) with the down projection's epilogue rows off
# (SHARPLIGHT_NATIVE_FP4_MOE_EPILOGUE_ROWS=0, #1426's kernel) and on (the default), and on with resident rows alone (form 1); the same results
# bit for bit give KL 0. usage (repo root): bench/results/s1953/parity.sh > bench/results/s1953/parity.log
M=~/models/hfsnap/Qwen3-30B-A3B-NVFP4; P=bench/PplBench/bin/Release/net11.0/PplBench; S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1953; mkdir -p $S
run() { echo "== $1"; local t=$1; shift; env "$@" timeout 1200 $P $M --text ~/data/wikitext2_test.txt --provider cuda --seq 2048 --chunk 2048 --tokens 4096 --dump $S/$t.f16 --dump-seqs 2 2>&1 | grep -E "predictions|PPL|ppl"; }
run before SHARPLIGHT_NATIVE_FP4_MOE_EPILOGUE_ROWS=0
run after X=1
run before1 SHARPLIGHT_NATIVE_FP4_MOE_EPILOGUE_ROWS=0 SHARPLIGHT_NATIVE_FP4_MOE_SINGLE_FORM=1
run after1 SHARPLIGHT_NATIVE_FP4_MOE_SINGLE_FORM=1
for t in after before1 after1; do echo "== $t vs before"; $P --compare $S/before.f16 $S/$t.f16 --seq 2048; cmp -s $S/before.f16 $S/$t.f16 && echo "identical bytes"; done
rm -f "${S:?}"/*.f16
