#!/bin/bash
# #333: #318's cache split on the EPYC 7663 (AVX2, 8 CCDs of 7 cores / 32 MB L3; Winograd from batch 4 there).
# Variants, interleaved per configuration: sl (this build, split by L3), nosplit (same build, SHARPLIGHT_CPU_NO_WINOGRAD_CACHE_SPLIT=1),
# base (BASE = OnnxBench.dll of a pre-#318 build, 80a7fd90: per-participant ranges, 640 KiB tasks). Rows from ../onnx-cpu-318/perop.sh.
# Variant kN (e.g. k640) = this build with SHARPLIGHT_CPU_WINOGRAD_SCRATCH_KB=N (task-size sweep), kNns the same without the split.
# §235: ab.jsonl (default variants, 6 rounds), sweep.jsonl (VARIANTS="k192 k320 k448 k640 k1024"), final.jsonl (VARIANTS="sl k192 nosplit base").
# shared.jsonl / rule.jsonl: one-off planner variants (temporary S333_* switches, not kept), see docs/benchmarks.md §235.2.
# "unpinned -" = the default thread count, 48 on 68a2a82ba96a (cgroup quota of 47.6 CPUs).
# usage: ab.sh <out.jsonl> [rounds]   env: VARIANTS (default "sl nosplit base"), MODELS, CONFIGS
OUT=${1:-ab.jsonl}; ROUNDS=${2:-3}
H=$(cd "$(dirname "$0")" && pwd)
NEW=${NEW:-$H/../../onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll}
BASE=${BASE:?OnnxBench.dll of the pre-#318 build}
VARIANTS=${VARIANTS:-"sl nosplit base"}
IFS=';' read -ra MODELS <<< "${MODELS:-resnet50-v1-12.json 8 20;resnet50-v1-12.json 16 10;survey/maskrcnn-12-photo.json 1 10}"
# CPUs 0-6 / 7-13 are one CCD each (L3 shared_cpu_list 0-6,56-62 / 7-13,63-69); unpinned "-" = default thread count.
IFS=';' read -ra CONFIGS <<< "${CONFIGS:-unpinned -;unpinned 56;0-13 14;0-6 7}"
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
    SHARPLIGHT_CPU_WINOGRAD_SCRATCH_KB=$kb SHARPLIGHT_CPU_NO_WINOGRAD_CACHE_SPLIT=$ns DLL=$d CORES=$pin THREADS=$th $H/../onnx-cpu-318/perop.sh \
      "$e $4/${5} r$r load$(cut -d' ' -f1 /proc/loadavg)" $1 $2 $3 >> $OUT
  done
done; done; done
