#!/bin/bash
# #1778 A/B: norm-written q8_1 rows for the int8 GEMMs' prompt steps (A = default, B = SHARPLIGHT_NORM_Q8_PREFILL=0), alternated ROUNDS
# times per model through bench/s1251_matrix.sh (ppN = N-token prefill at --batch 2048, mean of 5 runs; tgN = 64 decode steps).
# usage: bench/results/1778/ab.sh   env: ROUNDS (3), CTXS ("4096 32768"), AWQ / Q4KM (model paths), OUT (bench/results/1778/<host>)
set -u
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
AWQ=${AWQ:-$HOME/models/hfsnap/Qwen3.8-27B-AWQ-INT4}
Q4KM=${Q4KM:-$HOME/models/gguf/Qwen3.8-27B/Qwen3.8-27B-Q4_K_M.gguf}
OUT=${OUT:-$HERE/results/1778/$(hostname -s)}
export CTXS=${CTXS:-4096 32768} REPS=${REPS:-1}
for round in $(seq 1 "${ROUNDS:-3}"); do
  for m in awq q4km; do
    [ $m = awq ] && MP=$AWQ || MP=$Q4KM
    OUT_DIR=$OUT/r$round "$HERE/s1251_matrix.sh" sharplight-cuda "27b-$m-A" "$MP"
    OUT_DIR=$OUT/r$round "$HERE/s1251_matrix.sh" sharplight-cuda "27b-$m-B" "$MP" --toggle SHARPLIGHT_NORM_Q8_PREFILL=0
  done
done
grep -H "prefill" "$OUT"/r*/sharplight-cuda_*.txt | sed -E 's/.*r([0-9]+)\/sharplight-cuda_27b-([a-z0-9]+)-([AB]).txt:\[N=([0-9]+)\] prefill ([0-9]+) tok.*per run: prefill ([0-9.]+) ± ([0-9.]+) tok\/s.*/\2 N=\4 \3 r\1 \6 ± \7/' | sort
