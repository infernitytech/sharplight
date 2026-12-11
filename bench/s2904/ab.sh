#!/bin/bash
# usage: ab.sh "<shape>" "<routing list>" "<form A flags>" "<form B flags>" [rounds]: builds bench/s2768_moe for each routing and form
# (flags separated by ':'), then runs A and B interleaved for `rounds` rounds and prints each run's back-to-back µs (#2904).
HERE="$(cd "$(dirname "$0")" && pwd)"; shape=$1; routes=$2; A=$3; B=$4; R=${5:-3}
export BIN_DIR=${BIN_DIR:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/2904/ab}; mkdir -p "$BIN_DIR"
tag() { echo "$1" | sed 's/[,:]/_/g; s/=/~/g; s/[.]/p/g; s#/#^#g'; }
for r in $routes; do
  for f in "$A" "$B"; do BUILD_ONLY=1 bash "$HERE/../s2768_moe/run.sh" "$shape,$r:$f" > /dev/null 2>&1; done
  ra=(); rb=()
  for i in $(seq $R); do
    for f in A B; do fl=$([ $f = A ] && echo "$A" || echo "$B"); b=$BIN_DIR/m_$(tag "$shape,$r:$fl")
      v=$("$b" | grep -o 'back to back [0-9.]*' | awk '{print $4}'); h=$("$b" | grep -o 'hash [0-9a-f]*' | head -1)
      [ $f = A ] && ra+=($v) || rb+=($v); [ $i = 1 ] && eval "h$f='$h'"; done; done
  echo "$r  A: ${ra[*]}  B: ${rb[*]}  ($hA / $hB)"
done
