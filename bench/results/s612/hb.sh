#!/bin/bash
# usage: hb.sh <kernel file> <extra -D...>
K=${K:-4096}; N=${N:-12288}; FMT=${FMT:-4}; DUAL=${DUAL:-1}
args="$*"; out=${TMPDIR:-/tmp}/s612_bin_$(echo "$args K$K N$N F$FMT D$DUAL" | md5sum | cut -c1-12)
/usr/local/cuda/bin/nvcc -O3 -gencode arch=compute_120,code=sm_120 -std=c++17 -DMQN_FMT=$FMT -DK=$K -DN=$N -DMQN_DUAL=$DUAL ${@:2} \
  -DKFILE="\"$1\"" "$(dirname "$0")/../../s216_mmq/bench_mmq.cu" -o $out || exit 1
$out
