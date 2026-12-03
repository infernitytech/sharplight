#!/bin/bash
# usage: ab2.sh <tag> <sharplight server binary> <model dir> [concurrency list] — one bench/s16_serve.sh pass (ROUNDS, default 2), prints
# tok/s, ITL p50 and out_distinct_chunks_mean per round. Run from the repository root.
export VLLM_VENV=${VLLM_VENV:-~/.venvs/vllm} TEXT_CHECK=0
T=$1; S=$2; MP=$3; C=${4:-16}; O=${AB_OUT:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1159/ab2}/$T.$(date +%H%M%S); mkdir -p $O
ROUNDS=${ROUNDS:-2} OUT_DIR=$O SHARPLIGHT_SERVER=$S bench/s16_serve.sh sharplight m "$MP" "$C" --provider cuda > $O/run.txt 2>&1
echo -n "$T c$C: "; for f in $O/*_c*_r*.json; do python3 -c "import json;d=json.load(open('$f'));print(d['concurrency'],round(d['agg_tok_s']),round(d['itl_p50_ms'],2),round(d.get('out_distinct_chunks_mean',0),1),end=' | ')"; done; echo
