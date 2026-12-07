#!/bin/bash
# #2027: 64-row decode tiles of gemm_fp8_native.cu per shape (rotating cold weights, CUDA graph, µs at MSA / MSB rows, default 64 / 48):
# the four-stage ring (one block per SM) plain and with the tail split NativeFp8DualTailSplit would pick (wave = SMs), against two stages
# (two blocks per SM) plain and with the tail split on a wave of 2 SMs. usage (repository root): matrix.sh [DUAL=1] "K N" ...; env SMS (170).
H=bench/results/s2027/harness; S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/2027; mkdir -p $S; SMS=${SMS:-170}; D=${DUAL:-1}
rule() { python3 - "$@" <<'PY'
import sys
tiles,kb,wave=map(int,sys.argv[1:4])
full,rest=tiles//wave,tiles%wave
best=1
if full and rest:
    for s in range(2,9):
        if kb//s<4: break
        if kb%s==0 and rest*s<=wave: best=s
    if not(best>1 and full*kb+kb/best<(full+1)*kb*0.95): best=1
print(f"{full*wave if best>1 else 0} {best}")
PY
}
t() { bash $H/build.sh $S/m $(realpath src/Sharplight.Shaders/Kernels/gemm_fp8_native.cu) $k $n $D -DF8N_BM=64 -DF8N_BN=64 "$@" >/dev/null 2>&1 || { echo build-failed; return; }
      $S/m | grep graph | awk '{printf "%s / ", $4}'; }
for sh in "$@"; do set -- $sh; k=$1; n=$2; tiles=$((D ? n / 32 : n / 64)); kb=$((k / 128))
  for mode in 1 2; do
    read w s < <(rule $tiles $kb $((SMS * mode)))
    extra=""; [ $mode = 2 ] && extra="-DF8N_STAGES=2"
    line="K=$k N=$n dual=$D tiles=$tiles $([ $mode = 1 ] && echo '4 stages' || echo '2 stages')  plain: $(t $extra)"
    [ $s -gt 1 ] && [ $D = 1 ] && line="$line split $w+x$s: $(t $extra -DF8N_KSW=$w -DF8N_KS=$s)"
    echo "$line"
  done
done
