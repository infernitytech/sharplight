#!/bin/zsh
# serve_and_request.sh BIN LABEL PORT [serve args...]: starts `BIN serve` on Gemma 4 12B QAT (Metal, ctx 8192, KV q8_0; MODEL overrides),
# waits until it answers, runs shared_prompt_requests.py once per mode in MODES (dict | long, default dict) with ROUNDS rounds
# (default 2), then stops the server. Logs go to $OUT (default .).
BIN=$1; LABEL=$2; PORT=$3; shift 3
M=${MODEL:-~/models/gguf/gemma-4-12b-qat/gemma-4-12b-it-qat-q4_0.gguf}
$BIN serve $M --provider metal --ctx 8192 --kv-type q8_0 --urls http://127.0.0.1:$PORT "$@" > ${OUT:-.}/$LABEL.srv.log 2>&1 &
SP=$!
T0=$(date +%s)
until curl -s http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1; do sleep 1; kill -0 $SP 2>/dev/null || { echo "server died"; tail -20 ${OUT:-.}/$LABEL.srv.log; exit 1; }; done
echo "$LABEL ready after $(( $(date +%s) - T0 )) s"
for m in ${=MODES:-dict}; do python3 -I "$(dirname "$0")"/shared_prompt_requests.py http://127.0.0.1:$PORT "$LABEL-$m" $m ${ROUNDS:-2}; done
grep -E "Compiled .decode.|loaded in" ${OUT:-.}/$LABEL.srv.log
kill $SP; wait $SP 2>/dev/null
