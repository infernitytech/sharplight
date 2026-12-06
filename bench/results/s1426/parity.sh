#!/bin/bash
# #1426: Qwen3-30B-A3B-NVFP4 logits (2 wikitext-2 sequences of 2,048 tokens, 2,048-row steps) with main's down-projection kernel
# (plain tile, no weight hint, 4-byte bf16 stores, all fragments) against each form of this issue; the same results bit for bit give KL 0.
M=~/models/hfsnap/Qwen3-30B-A3B-NVFP4; P=bench/PplBench/bin/Release/net11.0/PplBench; S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1426; mkdir -p $S
run() { echo "== $1"; local t=$1; shift; env "$@" timeout 1200 $P $M --text ~/data/wikitext2_test.txt --provider cuda --seq 2048 --chunk 2048 --tokens 4096 --dump $S/$t.f16 --dump-seqs 2 2>&1 | grep -E "predictions|PPL|ppl"; }
run main SHARPLIGHT_NATIVE_FP4_MOE_SINGLE_FORM=0 SHARPLIGHT_NATIVE_FP4_MOE_WEIGHT_HINT=0 SHARPLIGHT_NATIVE_FP4_BF16_VEC=0 SHARPLIGHT_NATIVE_FP4_MOE_FSKIP=0
run form0 SHARPLIGHT_NATIVE_FP4_MOE_SINGLE_FORM=0
run form1 SHARPLIGHT_NATIVE_FP4_MOE_SINGLE_FORM=1
run form2 X=1
for t in form0 form1 form2; do echo "== $t vs main"; $P --compare $S/main.f16 $S/$t.f16 --seq 2048; cmp -s $S/main.f16 $S/$t.f16 && echo "identical bytes"; done
rm -f "${S:?}"/*.f16
