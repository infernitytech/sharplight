#!/bin/bash
# usage: ab.sh <tag> [env...]   one server, closed c1 (6 req) + closed c4 (16 req, texts) on Qwen4 NVFP4
set -u
TAG=$1; shift
cd ~/.multiclaude/workspaces/sharplight~multi/slot-1/sharplight-server/bench
M=${M:-$HOME/models/s1292/Qwen4-35B-A3B-NVFP4}
O=/tmp/s2849/ab; mkdir -p $O
env "$@" SHARPLIGHT_LOAD_TIMING=1 ServeBench/bin/Release/net11.0/sharplight-serve-bench $M --provider cuda --slots 64 --max-queue 256 --ctx 9216 --listen http://127.0.0.1:18452 --temp 0 > $O/$TAG.server.log 2>&1 &
SP=$!
for i in $(seq 1 150); do curl -s http://127.0.0.1:18452/v1/models >/dev/null 2>&1 && break; sleep 2; done
PY=~/.venvs/vllm/bin/python
for c in 1 4 16; do
  per=6; [ $c = 4 ] && per=4; [ $c = 16 ] && per=3
  $PY -I loadgen.py --url http://127.0.0.1:18452 --model m --ignore-eos --metrics --max-tokens 256 -c $c --per-worker $per --prompt-words 1000 --seed $((100+c)) --texts $O/$TAG.c$c.texts.jsonl --json $O/$TAG.c$c.json > /dev/null 2>&1
done
$PY -I loadgen.py --url http://127.0.0.1:18452 --model m --ignore-eos --metrics --max-tokens 256 -c 16 --per-worker 2 --prompt-words 8000 --seed 3 --json $O/$TAG.long16.json > /dev/null 2>&1
kill $SP; wait $SP 2>/dev/null
for f in $O/$TAG.c*.json $O/$TAG.long16.json; do python3 -c "import json,sys;d=json.load(open('$f'));print('$(basename $f)', 'ttft50 %.1f ttft95 %.1f itl99 %.1f tok/s %.0f err %d'%(d['ttft_p50_ms'],d['ttft_p95_ms'],d['itl_p99_ms'],d['agg_tok_s'],d['errors']))"; done
