#!/bin/bash
# bit-identity + timing: main vs new over forms
run() { # env... -- args
  local h1 h2
  r1=$(env "$@" "$(dirname "$0")"/hb.sh ${MAIN:-main.cu} $EXTRA 2>&1 | grep -E "^hash|us |check|y8|error" | tr '\n' ' ')
  r2=$(env "$@" "$(dirname "$0")"/hb.sh ${NEW:-new.cu} $EXTRA 2>&1 | grep -E "^hash|us |check|y8|error" | tr '\n' ' ')
  h1=$(echo "$r1" | grep -o 'hash [0-9a-f]*'); h2=$(echo "$r2" | grep -o 'hash [0-9a-f]*')
  t1=$(echo "$r1" | grep -o '[0-9.]* us'); t2=$(echo "$r2" | grep -o '[0-9.]* us')
  same=$([ "$h1" == "$h2" ] && [ -n "$h1" ] && echo SAME || echo DIFF)
  echo "$* $EXTRA | main $t1 new $t2 | $same | $(echo "$r2" | grep -o 'check[^)]*) [A-Z]*') $(echo "$r2" | grep -o 'y8: [^A-Z]*[A-Z]*')"
}
for FMT in 4 5 6 8; do
  if [ $FMT = 8 ]; then KK=4096; NN=4096; else KK=4096; NN=12288; fi
  for T in 40 100 128 144 200; do
    for BM in 64 128; do
      [ $BM = 64 ] && [ $T -gt 150 ] && continue
      EXTRA="-DTT=$T -DMQN_BM=$BM" run FMT=$FMT K=$KK N=$NN DUAL=0
    done
  done
  EXTRA="-DTT=144 -DMQN_BM=128" run FMT=$FMT K=$KK N=$NN DUAL=1
  EXTRA="-DTT=144 -DMQN_BM=128 -DMQN_SPLIT=3" run FMT=$FMT K=$KK N=4096 DUAL=0
done
EXTRA="-DTT=150 -DMQN_BM=128 -DMQN_Y8=1" run FMT=4 DUAL=1
EXTRA="-DTT=150 -DMQN_BM=128 -DMQN_RAW=0" run FMT=4 DUAL=0
EXTRA="-DTT=150 -DMQN_BM=128 -DMQN_MULTI=3 -DMULTI_O1=4096 -DMULTI_O2=5120 -DMQN_S0=1 -DMQN_S1=4 -DMQN_S2=4 -DMQN_SPLIT=4" run FMT=4 N=6144 DUAL=0
