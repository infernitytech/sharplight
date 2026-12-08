#!/bin/bash
# Gap analysis helper of #2236: Sharplight's per-kernel Metal profile at --bench N, summed per launch class.
# usage: bench/s2236/sharplight_profile.sh <model> <label> <N...>      env: OUT (default $SHARPLIGHT_SCRATCH/s2236, /tmp/sharplight/s2236)
# Writes <OUT>/prof_<label>_<N>.txt (the CLI's profile: GPU time per launch for the prefill and the 64 decode steps) and prints, per
# phase, the GPU total and the sums of the attention, FFN (matmul2), other matmul, logits and norm launches in ms.
# Profile mode runs every launch in its own command buffer: use the per-kernel sums, not its tok/s (docs/notes/metal.md).
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT=${OUT:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s2236}; mkdir -p "$OUT"
CLI=${SHARPLIGHT_CLI:-$ROOT/samples/Sharplight.Cli/bin/Release/net11.0/sharplight}
export SHARPLIGHT_MTL_PREFAULT_LOCK=${SHARPLIGHT_MTL_PREFAULT_LOCK:-0} SHARPLIGHT_MTL_NO_COPY=${SHARPLIGHT_MTL_NO_COPY:-0}
if [ -z "${DOTNET_ROOT:-}" ] && command -v dotnet > /dev/null 2>&1; then
  DOTNET_ROOT=$(dirname "$(readlink -f "$(command -v dotnet)" 2>/dev/null || command -v dotnet)"); export DOTNET_ROOT
fi
M=$1; L=$2; shift 2
for N in "$@"; do
  f=$OUT/prof_${L}_$N.txt
  SHARPLIGHT_MTL_PROFILE=1 SHARPLIGHT_PROFILE_TOP=400 SHARPLIGHT_BENCH_PREFILL_REPEATS=1 SHARPLIGHT_BENCH_DECODE_RUNS=1 \
    python3 "$ROOT/tools/gpu_lock.py" -- "$CLI" "$M" --provider metal --bench "$N" --ctx $((N + 128)) --batch 2048 > "$f" 2>&1
  python3 - "$f" "$L" "$N" <<'PY'
import re
import sys

section, sums = None, {}
for line in open(sys.argv[1]):
    m = re.match(r"--- (prefill|decode)", line)
    if m:
        section = m.group(1)
        continue
    m = re.match(r"GPU time ([\d.]+) ms", line)
    if m and section:
        sums.setdefault(section, {})["total"] = float(m.group(1))
        continue
    m = re.match(r"\s+([\d.]+) ms\s+[\d.]+%\s+\d+x\s+min\s+[\d.]+ us\s+(.*)", line)
    if m and section:
        name = m.group(2)
        kind = ("attention" if name.startswith("attention") else "logits" if "logits" in name else "ffn" if name.startswith("matmul2")
                else "matmul" if name.startswith("matmul") else "norm" if "Norm" in name else "other")
        sums[section][kind] = sums[section].get(kind, 0) + float(m.group(1))
for section, s in sums.items():
    print(sys.argv[2], sys.argv[3], section, " ".join(f"{k}={v:.0f}" for k, v in s.items()))
PY
done
