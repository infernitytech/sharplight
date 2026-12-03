#!/bin/bash
# One PplBench run of #1329's quality check (docs/benchmarks.md section 392): prints "<label> <toggles> PPL x" and keeps the full
# output in $LOG (per-sequence NLLs for bench/s1329/paired.py).
# usage: [MODEL=dir] [TEXT=wiki.test.raw] [PPL_ARGS="--tokens 1000000"] LOG=out.log bench/s1329/ppl.sh <label> [SHARPLIGHT_X=v ...]
# Run from the repository root after `dotnet build bench/PplBench -c Release`.
label=$1; shift
MODEL=${MODEL:-$HOME/models/s1292/Qwen3.8-27B-NVFP4}
TEXT=${TEXT:-$HOME/models/s1292/wikitext/wikitext-2-raw/wiki.test.raw}
r=$(env "$@" dotnet bench/PplBench/bin/Release/net11.0/PplBench.dll "$MODEL" --text "$TEXT" --provider cuda --score-from 1024 ${PPL_ARGS} 2>&1 \
  | tee "${LOG:-/dev/null}" | grep -E "^[0-9]+ sequences" | grep -oE "PPL [0-9.]+")
echo -e "$label\t$*\t$r"
