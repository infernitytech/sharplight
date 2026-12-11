#!/bin/bash
# #2887 model A/B: sharplight-server BatchBench prompt steps (one 1,000-token prompt; 8 x 256) with the 64 x 128 tile (new) and without
# (SHARPLIGHT_NATIVE_F16_SMALL_TILE=0, old), interleaved over ROUNDS; prints the step's GPU ms min per run.
# usage: ab.sh <checkpoint dir> [extra BatchBench args]   env: BB (BatchBench), ROUNDS (2), CELLS ("0+1000x1:2048 0+256x8:512"), OUT
set -u
BB=${BB:?BatchBench path}; M=${1:?checkpoint}; shift; O=${OUT:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/2887/ab}; mkdir -p "$O"
for r in $(seq "${ROUNDS:-2}"); do for cell in ${CELLS:-0+1000x1:2048 0+256x8:512}; do mix=${cell%:*}; ctx=${cell#*:}
  for v in new old; do t=(); [ $v = old ] && t=(--toggle SHARPLIGHT_NATIVE_F16_SMALL_TILE=0)
    f="$O/$(basename "$M")_${mix}_${v}_r$r.txt"
    "$BB" "$M" --provider cuda --slots 64 --ctx "$ctx" --batch 2048 --modes greedy --reps 10 --text --mixed "$mix" "${t[@]}" "$@" > "$f" 2>&1
    echo "$(basename "$M") $mix $v r$r: $(grep -E "^\| 0 \|" "$f" | awk -F'|' '{print $6}')"
  done; done; done
