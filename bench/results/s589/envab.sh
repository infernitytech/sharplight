#!/usr/bin/env bash
# usage: envab.sh "VAR=a VAR=b ..." model:batch ... — alternates this checkout's OnnxBench (or $DLL) under each env setting (one arm per
# word, "-" = none) on CUDA under fast precision, ROUNDS (default 3) rounds after a warm-up; prints min / GPU min ms per run.
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet SHARPLIGHT_ONNX_MODELS=~/models/onnx
B=${DLL:-bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll}; arms=$1; shift
for mb in "$@"; do m=${mb%:*}; b=${mb#*:}
 dotnet $B ~/models/onnx/${REF:-ref}/$m.json cuda --fast-precision --batch $b --runs 10 --budget-s 1 >/dev/null 2>&1
 for r in $(seq ${ROUNDS:-3}); do for arm in $arms; do e=$arm; [ "$arm" = - ] && e=
  env $e dotnet $B ~/models/onnx/${REF:-ref}/$m.json cuda --fast-precision --batch $b --runs 60 --budget-s 6 2>/dev/null | grep RESULT | \
   python3 -c "import json,sys; r=json.loads(sys.stdin.read()[7:]); print('r$r', '$m', 'b$b', '$arm', 'min', r.get('minMs'), 'gpu', r.get('gpuMinMs'), 'rms', '%.3g'%(r.get('worstRms') or 0))"
 done; done; done
