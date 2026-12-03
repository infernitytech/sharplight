#!/bin/zsh
# #910 (benchmarks §345): profiled attention of a pp2048 prefill (4 passes of 512 rows) on Metal, its fm_kv16 conversion share, the per-layer
# mean of the layers above / below 9.5 ms (Gemma 4: head size 512 / 256), then an unprofiled pp2048.
# usage: SHARPLIGHT_CLI=<path to Sharplight.Cli.dll> [KVT=q8_0|f16] attn.sh <gguf> [env...]
# e.g. attn.sh gemma.gguf SHARPLIGHT_ATTN_FM_TM_KVDEV=0    (K / V staged per tile, as before #910)
#      attn.sh gemma.gguf SHARPLIGHT_ATTN_FM_TM_KVCONV=0   (quantized caches staged, f16 caches read in place)
#      attn.sh gemma.gguf SHARPLIGHT_ATTN_FM_TM_CFG=32,16,1 (a fixed tile: queries, keys, 0 staged / 1 f32 / 2 f16-copy queries)
M=$1; shift
out=$(mktemp)
env "$@" SHARPLIGHT_MTL_PROFILE=1 SHARPLIGHT_PROFILE_TOP=5000 dotnet $SHARPLIGHT_CLI $M --provider metal --ctx 8192 --kv-type ${KVT:-q8_0} --batch 512 --bench 2048 > $out 2>&1
fb=$(grep -c "mtl\] fallback" $out)
awk '/prefill T=2048 profile/{f=1} /decode.*profile/{f=0} f' $out | grep " attention " > $out.pre
a=$(awk '{s+=$1} END {printf "%.1f", s}' $out.pre); k=$(grep kv16 $out.pre | awk '{s+=$1} END {printf "%.1f", s}')
w=$(grep -v kv16 $out.pre | awk '$1>9.5{s+=$1;n++} END {if(n) printf "%.2f x%d", s/n, n; else printf "-"}')
n=$(grep -v kv16 $out.pre | awk '$1<=9.5{s+=$1;n++} END {if(n) printf "%.2f x%d", s/n, n; else printf "-"}')
env "$@" dotnet $SHARPLIGHT_CLI $M --provider metal --ctx 8192 --kv-type ${KVT:-q8_0} --batch 512 --bench 2048 > $out 2>&1
pp=$(grep -o "prefill median of 5: [0-9.]* ms = [0-9.]* tok/s" $out | awk '{print $8}')
echo "attn $a kv16 $k big $w small $n | pp2048 $pp tok/s | fallbacks $fb"
rm -f $out $out.pre
