cd "$(dirname "$0")/../../.."
export DOTNET_ROOT=$HOME/.dotnet PATH=$HOME/.dotnet:$PATH
PB=bench/PplBench/bin/Release/net11.0/PplBench; M=$HOME/models/hfsnap/Qwen3-8B-FP4; O=bench/results/s1963
for n in 8192 2048; do for v in 1 0 1 0; do
  echo "== rows $n FP4_OUT_BF16=$v" >> $O/step${n}.txt
  SHARPLIGHT_FP4_OUT_BF16=$v $PB $M --provider cuda --text $HOME/data/wikitext2_test.txt --seq $n --chunk $n --tokens $((n * 9)) --prefill-only 2>&1 | grep -E "step ms|device" >> $O/step${n}.txt
done; done
for v in 1 0; do
  SHARPLIGHT_FP4_OUT_BF16=$v nsys profile -o ${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/1963/nsys_$v --force-overwrite true --trace cuda $PB $M --provider cuda --text $HOME/data/wikitext2_test.txt --seq 8192 --chunk 8192 --tokens 32768 --prefill-only > /dev/null 2>&1
  nsys stats --report cuda_gpu_kern_sum --format csv ${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/1963/nsys_$v.nsys-rep > ${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/1963/kern_$v.csv 2>/dev/null
done
echo DONE
