#!/bin/bash
# usage: sweep.sh <K> <N> <DUAL> <X_TOKEN> <SKEW> [TT]; builds (in parallel) and runs every launch shape of bench/s2768_moe/bench_moe.cu
# over RF / KS / RT / SG / ST / CT with the given routing skew (#2850). One line per shape: back-to-back µs, then the shape, sorted; BAD:
# a mismatch against the reference or a launch error (rings past the shared memory). EXTRA: more -D flags (":"-separated).
HERE="$(cd "$(dirname "$0")" && pwd)"; K=$1; N=$2; D=$3; XT=$4; SK=$5; TT=${6:-64}
export BIN_DIR=${BIN_DIR:-/tmp/s2850/bin} NVCC_CCBIN=${NVCC_CCBIN:-g++-15}
specs=()
for rf in 2 4; do for ks in 1 2 4; do for rt in 1 2 4; do for sg in 4 8 16; do for st in 2 3; do for ct in 1 2; do
  [ $(( K / 32 / ks % sg )) = 0 ] || continue; [ $((rt * ks)) -le 8 ] || continue
  specs+=("$K,$N,$D,$XT,$TT,-DSKEW=$SK:-DQ4D_RF=$rf:-DQ4D_KS=$ks:-DQ4D_RT=$rt:-DQ4D_SG=$sg:-DQ4D_STAGES=$st:-DCT=$ct${EXTRA:+:$EXTRA}")
done; done; done; done; done; done
printf '%s\n' "${specs[@]}" | BUILD_ONLY=1 xargs -P 16 -I{} bash "$HERE/../s2768_moe/run.sh" {} >/dev/null 2>&1
for s in "${specs[@]}"; do o=$(bash "$HERE/../s2768_moe/run.sh" "$s" 2>&1)
  r=$(grep -E "T= *[0-9]+ items" <<< "$o" | sed -E 's/.*(NT=[0-9]+ RF=[0-9]+ KS=[0-9]+ RT=[0-9]+ SG=[0-9]+ ST=[0-9]+ smem=[0-9]+ CT=[0-9]+).*back to back ([0-9.]+) us.*/\2 \1/')
  grep -qE "MISMATCH|error" <<< "$o" && r="BAD $r"; echo "${r:-FAIL $s}"; done | sort -n
