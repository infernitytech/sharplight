#!/bin/bash
# usage: exp.sh <variant> <concs> [ENV=VAL...] ; NVFP4 27B closed + poisson traced into ${EXP:-/tmp/s2432}/<variant>
v=$1; c=$2; shift 2
cd "${SERVER:-../sharplight-server}"
mkdir -p ${EXP:-/tmp/s2432}/$v
printf 'qwen27b-nvfp4.sharplight-cuda\tsharplight-cuda\tQwen3.8-27B-NVFP4\t-\n' > ${EXP:-/tmp/s2432}/cells.tsv
env "$@" SHARPLIGHT_SCHED_TRACE=1 OUT=${EXP:-/tmp/s2432}/$v CELLS=${EXP:-/tmp/s2432}/cells.tsv SKIP_DONE=0 SLOTS=64 CONCS="$c" PHASES="closed poisson" bench/s1452/run.sh qwen27b-nvfp4.sharplight-cuda > ${EXP:-/tmp/s2432}/$v/run.out 2>&1
python3 ${EXP:-/tmp/s2432}/res.py ${EXP:-/tmp/s2432}/$v
