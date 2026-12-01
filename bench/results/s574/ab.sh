#!/usr/bin/env bash
# usage: ab.sh <other OnnxBench.dll> model:batch ... — alternates this checkout's OnnxBench (B) with another build's (A, e.g. the
# branch base) on CUDA under fast precision, ROUNDS (default 3) rounds, warm-up run first; prints min / GPU min ms per run.
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet SHARPLIGHT_ONNX_MODELS=~/models/onnx
A=$1; shift; B=bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll
for mb in "$@"; do m=${mb%:*}; b=${mb#*:}
 dotnet $B ~/models/onnx/${REF:-ref}/$m.json cuda --fast-precision --batch $b --runs 10 --budget-s 1 >/dev/null 2>&1
 for r in $(seq ${ROUNDS:-3}); do for arm in A B; do [ $arm = A ] && dll=$A || dll=$B
  dotnet $dll ~/models/onnx/${REF:-ref}/$m.json cuda --fast-precision --batch $b --runs 60 --budget-s 6 2>/dev/null | grep RESULT | \
   python3 -c "import json,sys; r=json.loads(sys.stdin.read()[7:]); print('r$r', '$m', 'b$b', '$arm', 'min', r.get('minMs'), 'gpu', r.get('gpuMinMs'), 'rms', '%.3g'%(r.get('worstRms') or 0))"
 done; done; done
