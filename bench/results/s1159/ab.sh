#!/bin/bash
# usage: ab.sh <tag> <sharplight server binary> [concurrency list] — one bench/s16_serve.sh pass of Qwen3-30B-A3B-NVFP4 with that build
# (ROUNDS, default 2; NATURAL; TEXT_CHECK=0), plus the busy-GPU clock / temperature / power and the host load over it. Run from the repository root.
export VLLM_VENV=${VLLM_VENV:-~/.venvs/vllm} TEXT_CHECK=0
T=$1; S=$2; C=${3:-16}; O=${AB_OUT:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1159/ab}/$T.$(date +%H%M%S); mkdir -p $O
nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu,clocks_throttle_reasons.active --format=csv,noheader,nounits -lms 500 > $O/smi.txt &
SM=$!
( while :; do cat /proc/loadavg; sleep 2; done ) > $O/load.txt & LM=$!
ROUNDS=${ROUNDS:-2} OUT_DIR=$O SHARPLIGHT_SERVER=$S bench/s16_serve.sh sharplight q30 ~/models/hfsnap/Qwen3-30B-A3B-NVFP4 "$C" --provider cuda > $O/run.txt 2>&1
kill $SM $LM
R=$(grep -o '"agg_tok_s": [0-9]*\|"itl_p50_ms": [0-9.]\{4\}' $O/run.txt | sed 's/"[a-z_0-9]*": //' | paste -sd' ')
G=$(awk -F', ' '$4>50{n++;c+=$2;t+=$1;p+=$3} END{if(n) printf "busy %d smpl sm %.0f MHz temp %.0f pw %.0f",n,c/n,t/n,p/n}' $O/smi.txt)
L=$(awk '{s+=$1;n++} END{printf "load %.1f",s/n}' $O/load.txt)
echo "$T c$C: $R | $G | $L"
