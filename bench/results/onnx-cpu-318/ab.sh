#!/bin/bash
# #318 final A/B: this build (sl) against main (sl@main, BASE=OnnxBench.dll of a main build), interleaved rounds, default policy
# (SHARPLIGHT_CPU_WINOGRAD unset = auto). Rows from perop.sh (per-shape sums of the 3x3 convs' per-op minima + model min/median).
# usage: ab.sh <out.jsonl> [rounds]
OUT=${1:-ab.jsonl}; ROUNDS=${2:-3}
H=$(cd "$(dirname "$0")" && pwd)
NEW=${NEW:-$H/../../onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll}
BASE=${BASE:?OnnxBench.dll of the main build}
for r in $(seq 1 $ROUNDS); do
for m in "resnet50-v1-12.json 16 20" "resnet50-v1-12.json 32 10" "survey/maskrcnn-12-photo.json 1 10"; do
for c in "unpinned -" "0-15 16" "0-7 8"; do
  set -- $m $c
  for e in sl sl@main; do
    d=$NEW; [ $e = sl@main ] && d=$BASE
    pin=$4; [ "$pin" = unpinned ] && pin=
    th=$5; [ "$th" = - ] && th=
    DLL=$d CORES=$pin THREADS=$th $H/perop.sh "$e $4 r$r load$(cut -d' ' -f1 /proc/loadavg)" $1 $2 $3 >> $OUT
  done
done; done
# AVX2 tier (Winograd from batch 4 on both builds): ResNet-50 b8 on 16 threads over both CCDs
for e in sl sl@main; do
  d=$NEW; [ $e = sl@main ] && d=$BASE
  SHARPLIGHT_CPU_ISA=avx2 DLL=$d CORES=0-15 THREADS=16 $H/perop.sh "$e avx2-0-15 r$r load$(cut -d' ' -f1 /proc/loadavg)" resnet50-v1-12.json 8 20 >> $OUT
done
done
