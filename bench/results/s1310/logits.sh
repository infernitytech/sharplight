#!/bin/zsh
# #1310 correctness check: last-token logits of a 1,700-word prompt (one 2,048-row pass, every prompt GEMM on gemm_sg) as raw f32.
# usage: bench/results/s1310/logits.sh <out.bin> <model.gguf>   then python3 bench/results/s1310/cmp.py ref.bin out.bin
# References: SHARPLIGHT_GEMM_TM=0 (the simdgroup-matrix GEMM), --provider cpu via PROVIDER=cpu.
cd "${SHARPLIGHT_REPO:-$(git rev-parse --show-toplevel)}"
export DOTNET_ROOT=${DOTNET_ROOT:-$HOME/Library/Application Support/dotnetup/dotnet}
P=$(python3 -c "
import random
random.seed(1)
w='the of and to in a is that for it as was with be by on not he this are or his from at which but have an they you were her she there been one all we their has would when if so no will more can out other into its time only new some could these may two first then do any like my now over such our man me even most made after also did many off before must well back through years much where your way down should because each just those people how too little state good very make world still own see men work long get here between both life being under never day same another know while last might us great old year'.split()
print(' '.join(random.choice(w) for _ in range(1700)))")
samples/Sharplight.Cli/bin/Release/net11.0/sharplight "$2" --provider ${PROVIDER:-metal} --batch 2048 --ctx 4096 -p "$P" --logits "$1" > /dev/null 2>&1
