#!/bin/bash
# #1354: KL of Qwen3-30B-A3B-NVFP4's logits (2 wikitext-2 sequences of 2,048 tokens, 2,048-row steps) with bf16 per-item down rows against f32
# rows, beside a rounding-level baseline (the router on the older f16 form, SHARPLIGHT_NATIVE_F16_NARROW=0, §389).
M=~/models/hfsnap/Qwen3-30B-A3B-NVFP4; P=bench/PplBench/bin/Release/net11.0/PplBench; S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1354; mkdir -p $S
run() { echo "== $1"; local t=$1; shift; env "$@" timeout 1200 $P $M --text ~/data/wikitext2_test.txt --provider cuda --seq 2048 --chunk 2048 --tokens 4096 --dump $S/$t.f16 --dump-seqs 2 2>&1 | grep -E "predictions"; }
run f32 SHARPLIGHT_NATIVE_FP4_MOE_BF16_ROWS=0
run bf16 X=1
run narrow0 SHARPLIGHT_NATIVE_FP4_MOE_BF16_ROWS=0 SHARPLIGHT_NATIVE_F16_NARROW=0
echo "== bf16 rows vs f32 rows"; $P --compare $S/f32.f16 $S/bf16.f16 --seq 2048
echo "== router f16 form (rounding baseline) vs f32 rows"; $P --compare $S/f32.f16 $S/narrow0.f16 --seq 2048
rm -f "${S:?}"/*.f16
