#!/bin/zsh
# #1310: Sharplight Metal ppN / tgN on one GGUF, the #1251 / #1292 protocol (bench/s1251_matrix.sh: --bench N --ctx N+128 --batch 2048).
# usage: bench/results/s1310/ctx.sh <tag> <model.gguf> ["512 4096 16384 32768"]   (Q8_0 on the 16 GB Mac mini: SHARPLIGHT_MTL_PREFAULT_LOCK=0)
cd "${SHARPLIGHT_REPO:-$(git rev-parse --show-toplevel)}"
export DOTNET_ROOT=${DOTNET_ROOT:-$HOME/Library/Application Support/dotnetup/dotnet}
for N in ${=3:-512 4096 16384 32768}; do
  echo -n "$1 N=$N "
  SHARPLIGHT_BENCH_DECODE_RUNS=1 samples/Sharplight.Cli/bin/Release/net11.0/sharplight "$2" --provider metal --bench $N --ctx $((N + 128)) \
    --batch 2048 2>/dev/null | grep "^prefill" | sed -E 's/ \| decode: best ([0-9.]+).*prefill median of [0-9]+: [0-9.]+ ms = ([0-9.]+) tok\/s.*/ decode \1 median-pp \2/'
done
