#!/bin/bash
# #1361: wikitext-2 PPL (32K tokens, 2,048-row steps) of an NVFP4 / block-scaled FP8 model on CUDA by accumulation form of the
# block-scaled GEMMs (SWITCH=SHARPLIGHT_NATIVE_FP4_MMA_ADD or SHARPLIGHT_FP8_MMA_ADD = 0 / 1), with the f16 logits of the first 2
# sequences dumped for KL against the CPU reference, and as a rounding floor the default form with another attention kernel (FLOOR). MODEL=~/models/hfsnap/Qwen3-8B-FP4 SWITCH=SHARPLIGHT_NATIVE_FP4_MMA_ADD bash ppl.sh
D=${DOTNET_DIR:-$HOME/.dotnet}
export PATH=$D:$PATH DOTNET_ROOT=$D SHARPLIGHT_SCRATCH=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}
P=$(git rev-parse --show-toplevel)/bench/PplBench/bin/Release/net11.0/PplBench
M=${MODEL:?MODEL=<checkpoint folder>}
S=${SWITCH:?SWITCH=SHARPLIGHT_NATIVE_FP4_MMA_ADD or SHARPLIGHT_FP8_MMA_ADD}
T=${TEXT:-$HOME/data/wikitext2_test.txt}
O=${OUT:-$SHARPLIGHT_SCRATCH/s1361/$(basename $M)}
mkdir -p $O
for run in ${RUNS:-0 1}; do
  echo "== cuda $S=$run"
  env $S=$run $P $M --text $T --provider cuda --seq 2048 --chunk 2048 --tokens ${TOKENS:-32768} --dump $O/cuda_a$run.f16 --dump-seqs 2 2>&1 | grep -iE "ppl|perplex|nll"
done
# Rounding floor: the default form with a change that only rounds differently (FLOOR, default the generated attention instead of
# the native one; prompt steps of 1,024 rows are no floor: row-invariant kernels give the same logits bit for bit). FLOOR=0 skips it.
F=${FLOOR:-SHARPLIGHT_NATIVE_ATTN=0}
if [ "$F" != 0 ]; then
  echo "== cuda $S=0, $F"
  env $S=0 $F $P $M --text $T --provider cuda --seq 2048 --chunk 2048 --tokens ${TOKENS:-32768} --dump $O/cuda_floor.f16 --dump-seqs 2 2>&1 | grep -iE "ppl|perplex|nll"
fi
if [ ! -f $O/cpu.f16 ]; then
  echo "== cpu"
  $P $M --text $T --provider cpu --seq 2048 --chunk 2048 --tokens 4096 --dump $O/cpu.f16 --dump-seqs 2 2>&1 | grep -iE "ppl|perplex|nll"
fi
for run in ${RUNS:-0 1}; do echo "== KL cpu || cuda a$run"; $P --compare $O/cpu.f16 $O/cuda_a$run.f16 --vocab ${VOCAB:-151936}; done
echo "== KL cuda a0 || cuda a1"; $P --compare $O/cuda_a0.f16 $O/cuda_a1.f16 --vocab ${VOCAB:-151936}
if [ -f $O/cuda_floor.f16 ]; then echo "== KL cuda a0 || cuda a0 with $F"; $P --compare $O/cuda_a0.f16 $O/cuda_floor.f16 --vocab ${VOCAB:-151936}; fi
