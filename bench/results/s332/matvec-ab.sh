#!/bin/zsh
# Metal single-row matvec variants (#1051), interleaved per round: decode median tok/s and GPU ms per step for KV f16 / q8_0 at depth
# 512 / 2048 (the CLI's --bench N prefills N tokens, then decodes 64 steps). Written for the M1 Pro bench of #1051; runs on any Apple GPU.
#
# usage: matvec-ab.sh <model.gguf> [rounds (2)] [cli dll]
#   env VARIANTS="base half ..." picks variants (default: all below), KVS="f16 q8_0", DEPTHS="512 2048", PROFILE=1 adds one
#   SHARPLIGHT_MTL_PROFILE run per variant at the first KV / depth (per-kernel GPU ms per step, summed over layers).
# Output: one line per run, "<round> <variant> kv=<kv> d=<depth> decode=<tok/s median> gpu_ms=<median> wall_ms=<best>", then a summary
# of the best round per cell.
model=$1; rounds=${2:-2}
cli=${3:-$(dirname $0)/../../../samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll}
typeset -A V
V[base]=""                                                                  # the device family's defaults
V[fam10]="SHARPLIGHT_MTL_MV_FAMILY=10"                                       # M5 / M6 defaults: Q4_0 half-block steps + 8 SIMD-groups per row from K = 2048
V[fam7]="SHARPLIGHT_MTL_MV_FAMILY=7"                                         # M1-M4 defaults (the layout before #1051)
V[half]="SHARPLIGHT_MTL_MV_FAMILY=7 SHARPLIGHT_MTL_MV_Q4_HALF=1"             # Q4_0 half-block steps only
V[sg8]="SHARPLIGHT_MTL_MV_FAMILY=7 SHARPLIGHT_MTL_MV_SK_SG=8"                # 8 SIMD-groups per row (every K)
V[sg2]="SHARPLIGHT_MTL_MV_FAMILY=7 SHARPLIGHT_MTL_MV_SK_SG=2"                # 2 SIMD-groups per row
V[rows1]="SHARPLIGHT_MTL_MV_FAMILY=7 SHARPLIGHT_MV_ROWS=1"                   # one output row per threadgroup (default 2 for single matrices)
V[nr]="SHARPLIGHT_MTL_MV_NR=q4_0"                                            # llama.cpp's kernel_mul_mv_q4_0_f32 layout: 4 rows / SIMD-group, 2 SIMD-groups
V[nrall]="SHARPLIGHT_MTL_MV_NR=all"                                          # the same layout for every format (Q6_K logits too)
V[nr2]="SHARPLIGHT_MTL_MV_NR=all SHARPLIGHT_MTL_MV_NR_R0=2"                  # 2 rows per SIMD-group
V[nr8]="SHARPLIGHT_MTL_MV_NR=all SHARPLIGHT_MTL_MV_NR_R0=8"                  # 8 rows per SIMD-group
V[nrsg4]="SHARPLIGHT_MTL_MV_NR=all SHARPLIGHT_MTL_MV_NR_SG=4"                # 4 SIMD-groups per threadgroup
variants=(${=VARIANTS:-base fam10 half sg8 sg2 rows1 nr nrall nr2 nr8 nrsg4})
kvs=(${=KVS:-f16 q8_0}); depths=(${=DEPTHS:-512 2048})
out=$(mktemp -t sl-1051-ab)
for r in $(seq 1 $rounds); do
  for kv in $kvs; do for d in $depths; do for v in $variants; do
    res=$(env ${=V[$v]} dotnet $cli $model --provider metal --ctx 8192 --kv-type $kv --bench $d 2>&1)
    dec=$(echo "$res" | grep -o 'decode: best [0-9.]*, median [0-9.]*' | awk '{print $5}')
    gpu=$(echo "$res" | grep -o 'GPU ms/step: best [0-9.]*, median [0-9.]*' | awk '{print $6}')
    wall=$(echo "$res" | grep -o 'wall best [0-9.]*' | awk '{print $3}')
    line="r$r $v kv=$kv d=$d decode=${dec:-FAILED} gpu_ms=$gpu wall_ms=$wall"
    echo "$line" | tee -a $out
    [[ -z $dec ]] && echo "$res" | tail -5
  done; done; done
done
echo "--- best round per cell (decode tok/s / GPU ms per step)"
awk '{split($5,a,"="); split($6,b,"="); k=$2" "$3" "$4; if (!(k in best) || a[2]+0 > best[k]+0) {best[k]=a[2]; g[k]=b[2]}} END {for (k in best) print k, best[k], g[k]}' $out | sort
if [[ -n $PROFILE ]]; then
  for v in $variants; do
    echo "--- profile $v (kv=${kvs[1]} d=${depths[1]}): GPU ms per decode step by kernel"
    env ${=V[$v]} SHARPLIGHT_PROFILE_TOP=3000 SHARPLIGHT_MTL_PROFILE=1 dotnet $cli $model --provider metal --ctx 8192 --kv-type ${kvs[1]} --bench ${depths[1]} 2>&1 \
     | awk '/decode x64 profile/{f=1;next} f && / us /{t=$1; $1=$2=$3=$4=$5=$6=""; s=$0; gsub(/layers\.[0-9]+\./,"",s); gsub(/mul_[0-9]+/,"mul",s); gsub(/^ +/,"",s); a[s]+=t} END{for(k in a){printf "%8.3f ms  %s\n", a[k]/64, k; tot+=a[k]} printf "%8.3f ms  TOTAL\n", tot/64}' | sort -rn | head -10
  done
fi
rm -f $out
