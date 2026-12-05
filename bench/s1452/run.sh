#!/bin/bash
# #1452 serving matrix: every cell of cells.tsv through bench/s1452/serve.sh, gated like bench/s234_gate.sh (§333): a server run starts
# when the foreign SM use of the measured GPU is <= LIMIT % over 10 s and the host's 1 min load average is <= MAX_LOAD; it counts only
# when the foreign SM mean over the seconds in which the engine works (bench/s234_foreign.py) is <= LIMIT and the mean 1 min load
# average during the run (sampled every 10 s) is <= MAX_LOAD, else it goes to disturbed/try<N>/ and is repeated (3 tries). A cell
# whose start never gets quiet (30 min) is skipped; a later pass (finished cells are skipped) measures it.
#
# usage: bench/s1452/run.sh [cell-label-pattern...]    (no pattern: every cell; a pattern is a bash glob on the label, e.g. 'qwen27b-fp8.*')
# env: OUT (bench/results/s1452/<host>), MODELS_DIR (~/models/s1292), LIMIT (6), MAX_LOAD (16: the value #1021 used on this shared machine; human decision for #1452, 2026-12-05), PMON_GPU (first of CUDA_VISIBLE_DEVICES),
#      PER_SCALE_E4B (4: requests per stream x4 for the small Gemma 4 E4B; the --max-itl-ms rows (*-itl20) as their default rows since #1555; PER_SCALE_ITL=1 is the #1452 rule for them), SKIP_DONE (1: a cell whose textcheck.json exists is skipped), plus everything serve.sh reads.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; BENCH="$(cd "$HERE/.." && pwd)"
HOST=$(hostname -s)
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} SHARPLIGHT_VK_DEVICES=${SHARPLIGHT_VK_DEVICES:-0}
export OUT_DIR=${OUT:-$BENCH/results/s1452/$HOST}; mkdir -p "$OUT_DIR"
M=${MODELS_DIR:-$HOME/models/s1292}; LIMIT=${LIMIT:-6}; MAX_LOAD=${MAX_LOAD:-16}
G=${PMON_GPU:-${CUDA_VISIBLE_DEVICES%%,*}}
mon() { nvidia-smi pmon -i $G -s u -d 1 > $1.pmon.txt 2>&1 & MONP=$!
  nvidia-smi -i $G --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,utilization.gpu,clocks_event_reasons.active --format=csv -l 2 > $1.smi.txt 2>&1 & SMIP=$!
  ( while :; do cut -d' ' -f1 /proc/loadavg; sleep 10; done ) > $1.load & LDP=$!; }
unmon() { kill $MONP $SMIP $LDP; wait $MONP $SMIP $LDP 2> /dev/null; }
quiet() { # wait up to 30 min for foreign SM use <= LIMIT over 10 s and a 1 min load average <= MAX_LOAD
  local f l
  for i in $(seq 90); do nvidia-smi pmon -i $G -s u -d 1 -c 10 > $1; f=$(python3 "$BENCH/s234_foreign.py" $1 | cut -d' ' -f1); l=$(cut -d' ' -f1 /proc/loadavg)
    awk "BEGIN{exit !($f<=$LIMIT && $l<=$MAX_LOAD)}" && return 0; sleep 10; done; echo "never quiet (foreign SM $f %, load $l): skipped, next pass"; return 1; }
grep -v '^#' "$HERE/cells.tsv" | while IFS=$'\t' read -r label engine model args; do
  [ -n "$label" ] || continue
  if [ $# -gt 0 ]; then sel=0; for p in "$@"; do [[ $label == $p ]] && sel=1; done; [ $sel = 1 ] || continue; fi
  if [ "${SKIP_DONE:-1}" = 1 ] && [ -f "$OUT_DIR/$label.textcheck.json" ]; then echo "skip $label (done)"; continue; fi
  mp=$M/$model; [ "$args" = - ] && args=""
  for TRY in 1 2 3; do
    D=$OUT_DIR/.try/$label; rm -rf "$D"; mkdir -p "$D"; T=$D/$label.mon
    quiet $T.before.txt || break; echo "$(date +%T) $label try $TRY"
    mon $T
    # shellcheck disable=SC2086
    case $label in *-itl20) ps=${PER_SCALE_ITL:-} ;; *) ps= ;; esac
    [ -n "$ps" ] || case $label in e4b-*) ps=${PER_SCALE_E4B:-4} ;; *) ps=${PER_SCALE:-1} ;; esac
    PER_SCALE=$ps OUT_DIR=$D "$HERE/serve.sh" "$engine" "$label" "$mp" $args < /dev/null > "$D/$label.run.log" 2>&1; rc=$?
    unmon $T
    echo "rc=$rc" >> "$D/$label.run.log"
    f=$(python3 "$BENCH/s234_foreign.py" $T.pmon.txt); ld=$(awk '{s += $1; n++} END {printf "%.1f", n ? s / n : 0}' $T.load)
    echo "foreign mean max secs: $f; mean host load $ld" | tee $T.foreign.txt
    if awk "BEGIN{exit !(${f%% *}<=$LIMIT && $ld<=$MAX_LOAD)}"; then cp -r "$D/." "$OUT_DIR/"; break
    else mkdir -p "$OUT_DIR/disturbed/try$TRY"; cp -r "$D/." "$OUT_DIR/disturbed/try$TRY/"; fi
  done
  rm -rf "$D"; tail -3 "$OUT_DIR/$label.run.log" 2> /dev/null; sleep 10
done
rmdir "$OUT_DIR/.try" 2> /dev/null; echo ALLDONE
