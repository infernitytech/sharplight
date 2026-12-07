cd "$(dirname "$0")/../../.."
export DOTNET_ROOT=$HOME/.dotnet PATH=$HOME/.dotnet:$PATH
for v in 1 0; do
  SHARPLIGHT_FP4_OUT_BF16=$v bench/PplBench/bin/Release/net11.0/PplBench $HOME/models/hfsnap/Qwen3-8B-FP4 --provider cuda --text $HOME/data/wikitext2_test.txt --seq 3072 --chunk 1024 --tokens 1000000 --dump ${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/1963/dump_$v.f16 --dump-seqs 2 > bench/results/s1963/ppl_fp4out$v.txt 2>&1
done
bench/PplBench/bin/Release/net11.0/PplBench --compare ${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/1963/dump_0.f16 ${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/1963/dump_1.f16 > bench/results/s1963/kl_f32_bf16.txt 2>&1
echo DONE
