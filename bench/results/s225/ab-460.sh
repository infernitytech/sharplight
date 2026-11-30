# usage: ab.sh <provider vulkan|cuda> <rounds> <models...>; DebertaTests.Throughput GPU row, SHARPLIGHT_ATTN_FE 1 / 0 alternated
export DOTNET_ROOT=~/.local/share/dotnetup/dotnet PATH=~/.local/share/dotnetup/dotnet:$PATH SHARPLIGHT_VK_DEVICES=${SHARPLIGHT_VK_DEVICES:-0}
p=$1; n=$2; shift 2
[ $p = cuda ] && export SHARPLIGHT_TEST_PROVIDER=cuda
cd "$(dirname "$0")/${BIN:-../../../tests/Sharplight.Embeddings.Tests/bin/Release/net11.0}" || exit 1
for m in "$@"; do for i in $(seq $n); do for f in 1 0; do
 echo "$p $m FE=$f $(SHARPLIGHT_ATTN_FE=$f DEBERTA_BENCH_RUNS=${RUNS:-40} DEBERTA_BENCH_MODEL=$m dotnet Sharplight.Embeddings.Tests.dll -preEnumerateTheories -method '*DebertaTests.Throughput' -displayName '*vulkan")' -explicit only 2>&1 | grep -oE 'best .*tokens/s|Total:.*Failed: [0-9]+' | tr '\n' ' ') load $(cut -d' ' -f1 /proc/loadavg)"
done; done; done
