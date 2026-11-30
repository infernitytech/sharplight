#!/bin/bash
# usage: sweep.sh out_dir model_tag model_path T... ; env SEGS="1 2 3 4", extra env per run via PLANS="label:ENV=v,ENV2=v;..."
export PATH=~/.dotnet:$PATH DOTNET_ROOT=~/.dotnet
D=$(dirname "$0"); OUT=$1; TAG=$2; M=$3; shift 3
mkdir -p "$OUT"
for T in "$@"; do
  for plan in ${PLANS:-default:}; do
    label=${plan%%:*}; envs=${plan#*:}
    for S in ${SEGS:-1 2 3 4}; do
      f="$OUT/$TAG-$T-$label-s$S.txt"
      segenv=SHARPLIGHT_SSD_SEGMENTS=$S; [ "$S" = auto ] && segenv=SHARPLIGHT_SWEEP_AUTO=1
      env ${envs//,/ } $segenv DLL=$D/../../../samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll \
        bash $D/../s205/run.sh $T "$f" "$M" > /dev/null
      st=$(grep -E "delta_chunk_state" "$f" | head -1 | grep -oE "min +[0-9.]+ us" | grep -oE "[0-9.]+")
      fx=$(grep -E "delta_chunk_segfix" "$f" | head -1 | grep -oE "min +[0-9.]+ us" | grep -oE "[0-9.]+"); sp=$(grep -E "delta_chunk_segpass" "$f" | head -1 | grep -oE "min +[0-9.]+ us" | grep -oE "[0-9.]+"); fx="${fx:-0}+${sp:-0}"
      pp=$(grep -E "^prefill [0-9]+ tok" "$f" | grep -oE "best [0-9]+ ms = [0-9.]+ tok/s|median of 5: [0-9.]+ ms = [0-9.]+ tok/s" | tr "\n" " ")
      echo "$TAG T=$T $label S=$S state=$st fix=$fx | $pp"
    done
  done
done
