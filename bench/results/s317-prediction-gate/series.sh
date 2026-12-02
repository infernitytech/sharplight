#!/usr/bin/env bash
# series.sh <out dir>: ROUNDS x CAPS x variants, interleaved
out=$1; mkdir -p $out; cd $out
for r in $(seq 1 ${ROUNDS:-2}); do for cap in ${CAPS:-24G 16G}; do for v in ${VARIANTS:-base gate nogate nopred}; do
  unset SHARPLIGHT_EXPERT_PREDICT SHARPLIGHT_EXPERT_PREDICT_GATE; cli=../new-cli
  case $v in base) cli=../base-cli;; nogate) export SHARPLIGHT_EXPERT_PREDICT_GATE=0;; nopred) export SHARPLIGHT_EXPERT_PREDICT=0;; esac
  ../run.sh r${r}_${cap}_$v $cap $cli "${EXTRA[@]}"
done; done; done
