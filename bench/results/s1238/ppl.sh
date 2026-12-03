#!/bin/bash
# #1238: Qwen3.8-27B-FP8 wikitext-2 PPL over 8,192-token contexts, one-part delta rule (default) vs two parts. Noise references: two parts
# at 1,024-row steps (bit-identical here: the CUDA FP8 path is row-invariant) and precision-neutral reduction-order changes elsewhere in the
# GDN layers (#1215's old gated-norm layout, #1214's unmerged beta / alpha products). Logit dumps of the first context go to $DUMP (4 GB each),
# compared with bench/results/s1228/cmp.py. p1 also writes the token ids for bench/s1329/vllm_ppl.py.
# usage: bench/results/s1238/ppl.sh [arms...]   (repository root, PplBench Release built)
M=${M:-$HOME/models/hf/Qwen3.8-27B-FP8}; O=bench/results/s1238/ppl; DUMP=${DUMP:-$SHARPLIGHT_SCRATCH/s1238}; mkdir -p $O $DUMP
P=bench/PplBench/bin/Release/net11.0/PplBench
declare -A A=([p1]="1 2048" [p2]="2 2048" [p2_c1024]="2 1024" [p1_c1024]="1 1024"
  [p1_n0]="1 2048 --toggle NORM_SUBGROUP_ROWS=0" [p2_n0]="2 2048 --toggle NORM_SUBGROUP_ROWS=0"
  [p1_m0]="1 2048 --toggle MERGE_NARROW_PRODUCTS=0" [p2_m0]="2 2048 --toggle MERGE_NARROW_PRODUCTS=0")
for a in ${@:-p1 p2 p2_c1024}; do
  set -- ${A[$a]}; parts=$1; chunk=$2; shift 2
  ids=""; [ $a = p1 ] && ids="--ids $O/ids_8x8192.txt"
  $P "$M" --provider cuda --text ~/data/wikitext2_test.txt --seq 8192 --chunk $chunk --tokens 65536 --dump $DUMP/$a.f16 \
    --toggle DELTA_CHUNK_PARTS=$parts "$@" $ids > $O/$a.txt 2>&1
  echo "$a: $(tail -2 $O/$a.txt | head -1)"
done
