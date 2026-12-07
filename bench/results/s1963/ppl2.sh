cd "$(dirname "$0")/../../.."
export DOTNET_ROOT=$HOME/.dotnet PATH=$HOME/.dotnet:$PATH
until grep -q DONE ${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/1963/time.log; do sleep 10; done
PB=bench/PplBench/bin/Release/net11.0/PplBench; S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/1963; O=bench/results/s1963; T=$HOME/data/wikitext2_test.txt
$PB $HOME/models/hfsnap/Qwen3-8B-FP8 --provider cuda --text $T --seq 3072 --chunk 1024 --tokens 6144 --dump $S/dump_fp8.f16 --dump-seqs 2 > $O/ppl_fp8_2seq.txt 2>&1
$PB --compare $S/dump_fp8.f16 $S/dump_0.f16 > $O/kl_fp8_fp4f32.txt 2>&1
$PB --compare $S/dump_fp8.f16 $S/dump_1.f16 > $O/kl_fp8_fp4bf16.txt 2>&1
for v in 1 0; do
  SHARPLIGHT_FP4_OUT_BF16=$v $PB $HOME/models/hfsnap/Qwen3-8B-FP4 --provider cuda --text $T --seq 2048 --chunk 2048 --tokens 1000000 --score-from 1024 --bos auto > $O/ppl2048_fp4out$v.txt 2>&1
done
echo DONE
