#!/bin/zsh
# usage: prof.sh <rows> <tag> [env...] — sums the per-launch minima of attention (decode + combine) over the 28 layers
n=$1; tag=$2; shift 2
env "$@" dotnet bench/BatchBench/bin/Release/net11.0/BatchBench.dll ~/models/gguf/Qwen3-0.6B/Qwen3-0.6B-Q4_K_M.gguf --provider metal --slots 16 --ctx 1024 --depth ${DEPTH:-256} --sizes $n --modes greedy --profile $n --profile-mode greedy --profile-top 3000 ${=BBX} > ${OUT:-.}/$tag-$n.txt 2>&1
awk -v t="$tag" -v n=$n '/ us  attention .*attn combine/{c+=$6} / us  attention .*attn T=/{a+=$6} /^\| [0-9]/{w=$0} END{printf "%-12s rows %2d  attn %7.1f  combine %6.1f  total %7.1f us   %s\n",t,n,a,c,a+c,w}' ${OUT:-.}/$tag-$n.txt
