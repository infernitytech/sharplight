#!/bin/bash
# #2541: wall ms per decode step of <rows> rows by depth (bench/PplBench --chunk <rows> --prefill-only: every step is a <rows>-row decode
# launch one sequence deep), for one form. Build bench/PplBench first (dotnet build bench/PplBench -c Release).
# usage: bench/s2541/rows.sh <model> <label> <rows> <depth> [NAME=VALUE ...]     (NAME=VALUE: SHARPLIGHT_* switches of this run)
# env: TEXT (default ~/models/s2236/wikitext/wikitext-2-raw/wiki.test.raw), QUIET (as bench/s2465/watt.sh)
# Prints the mean ms per step in the bands 0-512, 512-1.5K, 1.5-2.5K, 3.5-4.5K and 7.5K-<depth> keys.
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
if [ -z "${DOTNET_ROOT:-}" ] && command -v dotnet > /dev/null 2>&1; then
  DOTNET_ROOT=$(dirname "$(readlink -f "$(command -v dotnet)" 2>/dev/null || command -v dotnet)"); export DOTNET_ROOT
fi
M=$1; L=$2; R=$3; N=$4; shift 4
if [ -n "${QUIET:-}" ]; then
  for _ in $(seq 60); do
    IDLE=$(top -l 2 -n 0 -s 5 | awk '/CPU usage/ { v = $7 } END { sub("%", "", v); print int(v) }')
    [ "${IDLE:-0}" -ge "$QUIET" ] && break
    sleep 5
  done
fi
env "$@" python3 "$ROOT/tools/gpu_lock.py" -- dotnet "$ROOT/bench/PplBench/bin/Release/net11.0/PplBench.dll" "$M" --provider metal \
  --text "${TEXT:-$HOME/models/s2236/wikitext/wikitext-2-raw/wiki.test.raw}" --chunk "$R" --seq "$N" --tokens "$N" --prefill-only 2>&1 |
  awk -v l="$L" -v r="$R" '/^step ms/ {
    sub(/^[^:]*: /, ""); sub(/;.*/, ""); n = split($0, a, " ")
    for (i = 1; i <= n; i++) { d = (i - 1) * r; b = d < 512 ? 0 : d < 1536 ? 1 : d < 2560 ? 2 : d >= 3584 && d < 4608 ? 3 : d >= 7680 ? 4 : -1; if (b >= 0 && i > 2) { s[b] += a[i]; c[b]++ } }
    printf "%s rows %d: ms per step at depth <512 %.3f, ~1K %.3f, ~2K %.3f, ~4K %.3f, 7.7K+ %.3f\n", l, r, s[0] / c[0], c[1] ? s[1] / c[1] : 0, c[2] ? s[2] / c[2] : 0, c[3] ? s[3] / c[3] : 0, c[4] ? s[4] / c[4] : 0 }'
