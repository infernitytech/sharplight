#!/bin/bash
# #1965: Qwen3-30B-A3B-NVFP4 logits (2 wikitext-2 sequences of 2,048 tokens, 2,048-row steps) with the down projection's stages released
# after their last products ("before": SHARPLIGHT_NATIVE_FP4_MOE_EARLY_RELEASE=0) against the new default (after their last fragment
# loads, F4_RLOADS); the same results bit for bit give KL 0.
# usage (repo root): bench/results/s1965/parity.sh > bench/results/s1965/parity.log
M=~/models/hfsnap/Qwen3-30B-A3B-NVFP4; P=bench/PplBench/bin/Release/net11.0/PplBench; S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1965; mkdir -p $S
run() { echo "== $1"; local t=$1; shift; env "$@" timeout 1200 $P $M --text ~/data/wikitext2_test.txt --provider cuda --seq 2048 --chunk 2048 --tokens 4096 --dump $S/$t.f16 --dump-seqs 2 2>&1 | grep -E "predictions|PPL|ppl"; }
run before SHARPLIGHT_NATIVE_FP4_MOE_EARLY_RELEASE=0
run early X=1
echo "== early vs before"; $P --compare $S/before.f16 $S/early.f16 --seq 2048; cmp -s $S/before.f16 $S/early.f16 && echo "identical bytes"
rm -f "${S:?}"/*.f16
