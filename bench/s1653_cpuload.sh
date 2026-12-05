#!/bin/bash
# #1653 (docs/benchmarks/1653.md): serving under controlled CPU contention. Starts N busy loops pinned to a CPU set, then runs
# bench/s16_serve.sh (server and loadgen) pinned to the same set, so the burners take CPU time from the serving stack only, not
# from the other jobs of a shared machine.
# usage: s1653_cpuload.sh <out dir> <burners> [extra server args...]
# env: CPUS (8-15,24-31: 8 cores with their SMT siblings), ENG (sharplight | vllm), MODEL (~/models/hfsnap/gpt-oss-20b), CONCS (64),
#      ROUNDS (3), PROFILE=1 (SHARPLIGHT_STEP_PROFILE into <out dir>/steps.csv; bench/s1653_idle.py reads it), VLLM_VENV (~/.venvs/vllm).
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=$1; NB=$2; shift 2
CPUS=${CPUS:-8-15,24-31}; ENG=${ENG:-sharplight}; MODEL=${MODEL:-$HOME/models/hfsnap/gpt-oss-20b}
mkdir -p "$OUT"
PIDS=()
for _ in $(seq "$NB"); do taskset -c "$CPUS" bash -c 'while :; do :; done' & PIDS+=($!); done
( while :; do cat /proc/loadavg; sleep 5; done ) > "$OUT/load.txt" & PIDS+=($!)
trap 'kill "${PIDS[@]}" 2>/dev/null' EXIT
X=(); [ "$ENG" = sharplight ] && X=(--provider cuda)
SHARPLIGHT_STEP_PROFILE=${PROFILE:+$OUT/steps.csv} OUT_DIR=$OUT ROUNDS=${ROUNDS:-3} SLOTS=64 TEXT_CHECK=0 VLLM_VENV=${VLLM_VENV:-$HOME/.venvs/vllm} \
  taskset -c "$CPUS" "$HERE/s16_serve.sh" "$ENG" gpt-oss-20b "$MODEL" "${CONCS:-64}" "${X[@]}" "$@"
