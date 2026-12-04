#!/bin/bash
# #1358: wikitext-2 PPL (32K tokens, 2,048-row steps) of a bf16 model on CUDA by accumulation form of the f16 GEMM's prompt tiles
# (SHARPLIGHT_NATIVE_F16_MMA_ADD=0 / 1; the chunked numbers of docs/benchmarks/1358.md were taken with an earlier toggle of this branch),
# with the f16 logits of the first 2 sequences dumped for KL against the CPU (f32) reference.
export PATH=~/.local/share/dotnetup/dotnet:$PATH DOTNET_ROOT=~/.local/share/dotnetup/dotnet SHARPLIGHT_SCRATCH=$HOME/scratch/sharplight
P=$(git rev-parse --show-toplevel)/bench/PplBench/bin/Release/net11.0/PplBench
M=${MODEL:-~/models/hf/Llama-3.2-1B-Instruct}
O=${OUT:-$HOME/scratch/sharplight/s1358/$(basename $M)}
mkdir -p $O
for run in ${RUNS:-0 1}; do
  echo "== cuda mma-add $run"
  SHARPLIGHT_NATIVE_F16_MMA_ADD=$run $P $M --text ~/data/wikitext2_test.txt --provider cuda --seq 2048 --chunk 2048 --tokens ${TOKENS:-32768} --dump $O/cuda_a$run.f16 --dump-seqs 2 2>&1 | grep -iE "ppl|perplex|nll"
done
if [ ! -f $O/cpu.f16 ]; then
  echo "== cpu"
  $P $M --text ~/data/wikitext2_test.txt --provider cpu --seq 2048 --chunk 2048 --tokens 4096 --dump $O/cpu.f16 --dump-seqs 2 2>&1 | grep -iE "ppl|perplex|nll"
fi
for run in ${RUNS:-0 1}; do echo "== KL cpu || cuda a$run"; $P --compare $O/cpu.f16 $O/cuda_a$run.f16 --vocab ${VOCAB:-128256}; done
echo "== KL cuda a0 || cuda a1"; $P --compare $O/cuda_a0.f16 $O/cuda_a1.f16 --vocab ${VOCAB:-128256}
