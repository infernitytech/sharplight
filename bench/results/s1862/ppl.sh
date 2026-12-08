#!/bin/bash
# #1862: PplBench with SHARPLIGHT_ATTN_GATE=1 / 0 at Strict and Reduced (as #1480.3: README + api-overview as text, 4 x 2,048 rows), then --compare
# of the logit dumps (all 4 sequences, 248,320-wide vocabulary).
cd "$(dirname "$0")/../../.."
export PATH=~/.dotnet:$PATH
S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/1862; mkdir -p $S
model=${1:-Qwen3.8-27B-FP8}
cat README.md docs/api-overview.md > $S/text.txt
nice dotnet build bench/PplBench -c Release 2>&1 | grep -E " error " | head -3
for p in strict reduced; do
  for g in 1 0; do
    dotnet bench/PplBench/bin/Release/net11.0/PplBench.dll ~/models/hf/$model --provider cuda --text $S/text.txt --seq 2048 --chunk 2048 --tokens 8192 \
      --dump $S/logits_${p}_g$g.bin --dump-seqs 4 --toggle SHARPLIGHT_ATTN_GATE=$g --toggle SHARPLIGHT_MATRIX_PRECISION=$p > $S/ppl_${p}_g$g.txt 2>&1
    echo "$p g$g: $(grep '^4 sequences' $S/ppl_${p}_g$g.txt)"
  done
  echo "$p compare: $(dotnet bench/PplBench/bin/Release/net11.0/PplBench.dll --compare $S/logits_${p}_g1.bin $S/logits_${p}_g0.bin --vocab 248320 | tee $S/compare_$p.txt)"
  rm -f $S/logits_${p}_g1.bin $S/logits_${p}_g0.bin
done
