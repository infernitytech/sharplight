#!/bin/bash
# #2427 quality gate of the bf16 residual stream on Metal: wikitext-2 PPL (chunks of 2,048 rows, so every pass takes the planes) and the
# KL of the logits of the first two sequences against the f32 stream, with SHARPLIGHT_RESIDUAL_BF16=0 / 1.
# usage: bench/s2427/quality.sh <model folder> <label> [tokens (65536)]     env: WIKITEXT, OUT ($SHARPLIGHT_SCRATCH/2427), VOCAB (151936)
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
M=$1; L=$2; TOKENS=${3:-65536}
OUT=${OUT:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/2427}; mkdir -p "$OUT"
W=${WIKITEXT:-$HOME/models/s2236/wikitext/wikitext-2-raw/wiki.test.raw}
P=$ROOT/bench/PplBench/bin/Release/net11.0/PplBench
if [ -z "${DOTNET_ROOT:-}" ] && command -v dotnet > /dev/null 2>&1; then
  DOTNET_ROOT=$(dirname "$(readlink -f "$(command -v dotnet)" 2>/dev/null || command -v dotnet)"); export DOTNET_ROOT
fi
for v in 0 1; do
  SHARPLIGHT_RESIDUAL_BF16=$v python3 "$ROOT/tools/gpu_lock.py" -- "$P" "$M" --provider metal --text "$W" --seq 2048 --chunk 2048 --tokens "$TOKENS" \
    > "$OUT/ppl_${L}_$v.txt" 2>&1
  echo "$L residual_bf16=$v $(grep -E 'predictions, mean NLL' "$OUT/ppl_${L}_$v.txt" || tail -1 "$OUT/ppl_${L}_$v.txt")"
  SHARPLIGHT_RESIDUAL_BF16=$v python3 "$ROOT/tools/gpu_lock.py" -- "$P" "$M" --provider metal --text "$W" --seq 2048 --chunk 2048 --tokens 4096 \
    --dump "$OUT/${L}_$v.f16" --dump-seqs 2 > "$OUT/dump_${L}_$v.txt" 2>&1
done
"$P" --compare "$OUT/${L}_0.f16" "$OUT/${L}_1.f16" --vocab "${VOCAB:-151936}" 2>&1 | tail -6
rm -f "$OUT/${L}_0.f16" "$OUT/${L}_1.f16"
