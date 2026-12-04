#!/bin/zsh
# usage: serving.sh <outdir>  (#976, as §302 / §314: 8 concurrent Llama-3.1-8B chats of 256 prompt + 128 generated tokens,
# Sharplight BatchBench --engine 8 against llama-server -np 8 with llama_server_chats.py; two rounds each, alternating)
source "${ENV_SH:-bench/results/s297/env.sh}"
O=${1:-/tmp/s976}; mkdir -p $O
B=${BATCHBENCH:-bench/BatchBench/bin/Release/net11.0/BatchBench.dll}
LS=${LB:h}/llama-server
for r in 1 2; do
  echo "== round $r sharplight $(uptime | sed 's/.*load/load/')" >> $O/serving.log
  dotnet $B $L8 --provider metal --slots 8 --ctx 1024 --engine 8 --gen 128 2>&1 | grep -E "^(device|decoder|engine)" >> $O/serving.log
  echo "== round $r llama-server $(uptime | sed 's/.*load/load/')" >> $O/serving.log
  $LS -m $L8 -ngl 99 -fa on -np 8 -c 8192 --port 8976 > /dev/null 2>&1 &
  pid=$!
  until curl -sf http://127.0.0.1:8976/health >/dev/null; do sleep 1; done
  python3 -I ${0:h}/llama_server_chats.py 8976 8 2 >> $O/serving.log 2>&1
  kill $pid; wait $pid 2>/dev/null
done
