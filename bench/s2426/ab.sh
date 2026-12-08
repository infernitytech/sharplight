#!/bin/bash
# #2426: A/B of the f16 rows around the prompt attention on Metal (fm's f16 output rows, the value projection's cache store, f16 query
# words out of the rope) against the three switches off, alternating the sides' order from round to round (back-to-back long prefills
# drift, docs/benchmarks/2318.md §2318.3).
# usage: bench/s2426/ab.sh <model dir> <label> [rounds (4)]      env: PP ("512 2048 4096"), TG ("1": --bench 1 = decode at depth 0),
#        OUT (default $SHARPLIGHT_SCRATCH/s2426), SIDES ("on off"; a side "o" / "q" / "v" switches only that part on)
# Appends to <OUT>/ab_<label>.tsv: label, N, side, round, prefill tok/s (mean of the runs), decode tok/s (mean of the runs), load average.
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT=${OUT:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s2426}; mkdir -p "$OUT"
CLI=${SHARPLIGHT_CLI:-$ROOT/samples/Sharplight.Cli/bin/Release/net11.0/sharplight}
export SHARPLIGHT_MTL_PREFAULT_LOCK=${SHARPLIGHT_MTL_PREFAULT_LOCK:-0} SHARPLIGHT_MTL_NO_COPY=${SHARPLIGHT_MTL_NO_COPY:-0}
if [ -z "${DOTNET_ROOT:-}" ] && command -v dotnet > /dev/null 2>&1; then
  DOTNET_ROOT=$(dirname "$(readlink -f "$(command -v dotnet)" 2>/dev/null || command -v dotnet)"); export DOTNET_ROOT
fi
M=$1; L=$2; ROUNDS=${3:-4}
PP=${PP:-512 2048 4096}; TG=${TG:-1}; SIDES=${SIDES:-on off}
one() {  # one <N> <side> <round>
  local o=0 q=0 v=0
  case $2 in on) o=1 q=1 v=1 ;; o) o=1 ;; q) q=1 ;; v) v=1 ;; esac
  local line
  line=$(SHARPLIGHT_ATTN_FM_O_F16=$o SHARPLIGHT_ATTN_FM_Q16=$q SHARPLIGHT_SG_CACHE_STORE=$v SHARPLIGHT_BENCH_DECODE_RUNS=3 SHARPLIGHT_BENCH_PREFILL_REPEATS=2 \
    python3 "$ROOT/tools/gpu_lock.py" -- "$CLI" "$M" --provider metal --bench "$1" --ctx $(($1 + 128)) --batch 2048 2> /dev/null | grep -E '^prefill')
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$L" "$1" "$2" "$3" \
    "$(echo "$line" | sed -E 's/.*per run: prefill ([0-9.]+).*/\1/')" "$(echo "$line" | sed -E 's/.*, decode ([0-9.]+) .*/\1/')" \
    "$(sysctl -n vm.loadavg | awk '{ print $2 }')" | tee -a "$OUT/ab_$L.tsv"
}
for r in $(seq "$ROUNDS"); do
  order=$SIDES
  [ $((r % 2)) = 0 ] && order=$(echo $SIDES | tr ' ' '\n' | tail -r | tr '\n' ' ')
  for N in $PP $TG; do
    for side in $order; do one "$N" "$side" "$r"; done
  done
done
python3 - "$OUT/ab_$L.tsv" <<'PY'
import collections
import sys

pp, tg = collections.defaultdict(list), collections.defaultdict(list)
for line in open(sys.argv[1]):
    label, n, side, _, prefill, decode, _ = line.rstrip("\n").split("\t")
    pp[(int(n), side)].append(float(prefill))
    tg[(int(n), side)].append(float(decode))
for n in sorted({k[0] for k in pp}):
    values = tg if n == 1 else pp
    print(("tg0" if n == 1 else f"pp{n}") + ": " + ", ".join(
        f"{side} best {max(values[(m, side)]):.1f} / mean {sum(values[(m, side)]) / len(values[(m, side)]):.1f}" for (m, side) in sorted(values) if m == n))
PY
