#!/bin/bash
# #1944: PPL (whole wikitext-2) and logit dumps (first 2 sequences) with the residual stream f32 (0) / bf16 (1).
P=bench/PplBench/bin/Release/net11.0/PplBench; O=bench/results/s1944/ppl; S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1944; mkdir -p $S
T="--provider cuda --text $HOME/data/wikitext2_test.txt --seq 3072 --chunk 1024"
for v in 0 1; do SHARPLIGHT_RESIDUAL_BF16=$v $P $HOME/models/hf/Qwen3-8B-FP8 $T --tokens 300000 > $O/fp8_res$v.txt 2>&1; done
for m in FP4 FP8; do for v in 0 1; do
  SHARPLIGHT_RESIDUAL_BF16=$v $P $HOME/models/hf/Qwen3-8B-$m $T --tokens 6144 --dump $S/${m}_$v.f16 --dump-seqs 2 > $O/dump_${m}_$v.txt 2>&1
done; done
for pair in "FP8_0 FP4_0" "FP8_0 FP4_1" "FP4_0 FP4_1" "FP8_0 FP8_1"; do set -- $pair
  echo "== $1 || $2"; $P --compare $S/$1.f16 $S/$2.f16 --vocab 151936 2>&1 | tail -4
done > $O/kl.txt
