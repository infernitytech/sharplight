#!/bin/bash
# #332: #318's Winograd cache split / task bound on the Ryzen 9950X (Zen 5, AVX-512, two CCDs: CPUs 0-7,16-23 / 8-15,24-31).
# Variants, interleaved per configuration and round: sl (this build), direct (this build, SHARPLIGHT_CPU_WINOGRAD=0), nosplit
# (SHARPLIGHT_CPU_NO_WINOGRAD_CACHE_SPLIT=1), base (BASE = OnnxBench.dll of the pre-#318 build 80a7fd90), kN / kNns = task bound of N KiB
# (SHARPLIGHT_CPU_WINOGRAD_SCRATCH_KB=N) with / without the split. Rows from ../onnx-cpu-318/perop.sh.
# usage: ab.sh <out.jsonl> [rounds]   env: VARIANTS, MODELS, CONFIGS (';'-separated "cores threads"), SHARPLIGHT_CPU_ISA
OUT=${1:-ab.jsonl}; ROUNDS=${2:-3}
H=$(cd "$(dirname "$0")" && pwd)
NEW=${NEW:-$H/../../onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll}
BASE=${BASE:?OnnxBench.dll of the pre-#318 build}
VARIANTS=${VARIANTS:-"sl base direct nosplit"}
IFS=';' read -ra MODELS <<< "${MODELS:-resnet50-v1-12.json 16 20;resnet50-v1-12.json 32 10;survey/maskrcnn-12-photo.json 1 10}"
IFS=';' read -ra CONFIGS <<< "${CONFIGS:-unpinned -;0-15 16;0-7 8}"
for r in $(seq 1 $ROUNDS); do
for m in "${MODELS[@]}"; do
for c in "${CONFIGS[@]}"; do
  set -- $m $c
  for e in $VARIANTS; do
    d=$NEW; [ $e = base ] && d=$BASE
    pin=$4; [ "$pin" = unpinned ] && pin=
    th=$5; [ "$th" = - ] && th=
    ns=; case $e in nosplit|k*ns) ns=1;; esac
    kb=; case $e in k*) kb=${e#k}; kb=${kb%ns};; esac
    w=; [ $e = direct ] && w=0
    SHARPLIGHT_CPU_WINOGRAD=$w SHARPLIGHT_CPU_WINOGRAD_SCRATCH_KB=$kb SHARPLIGHT_CPU_NO_WINOGRAD_CACHE_SPLIT=$ns DLL=$d CORES=$pin THREADS=$th \
      "$H/../onnx-cpu-318/perop.sh" "$e $4/$5 r$r load$(cut -d' ' -f1 /proc/loadavg)" $1 $2 $3 >> "$OUT"
  done
done; done; done
