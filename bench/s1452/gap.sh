#!/bin/bash
# #1452 gap decomposition of one checkpoint (bench/s1452/README.md "Gaps"): per-kernel profiles of the 64-row decode step and a 2,048-row
# prompt step on Sharplight (BatchBench --profile) and vLLM (bench/s54_vllm_decode_profile.py), both through bench/results/s1021/profile.sh,
# then a Sharplight server with the scheduler trace (SHARPLIGHT_SCHED_TRACE=1, stderr -> <label>.server.log) and the step profile
# (SHARPLIGHT_STEP_PROFILE CSV) for the closed-loop cells of TRACE_CONCS.
#
# usage: gap.sh <name> <checkpoint> [extra Sharplight serve args...]        (run from anywhere; GPU quiet: gate it like run.sh)
# env: OUT (bench/results/s1452/<host>/gap), TRACE_CONCS ("16 64"), STEPS (prof trace; which parts to run), ONLY (sl|vllm for profile.sh)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; BENCH="$(cd "$HERE/.." && pwd)"; cd "$BENCH/.."
N=$1; M=$2; shift 2
O=${OUT:-$BENCH/results/s1452/$(hostname -s)/gap}; mkdir -p "$O"
STEPS=${STEPS:-prof trace}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
case " $STEPS " in *" prof "*)
  "$BENCH/gpu_check.sh" > "$O/${N}_prof.gpu.txt"
  OUT=$O/prof bash "$BENCH/results/s1021/profile.sh" "$N" "$M" ;;
esac
case " $STEPS " in *" trace "*)
  SHARPLIGHT_SCHED_TRACE=1 SHARPLIGHT_STEP_PROFILE=$O/$N.steps.csv OUT_DIR=$O PHASES=closed CONCS="${TRACE_CONCS:-16 64}" \
    "$HERE/serve.sh" sharplight-cuda "$N.trace" "$M" "$@"
  gzip -f "$O/$N.trace.server.log" "$O/$N.steps.csv" 2> /dev/null ;;
esac
echo "gap done $N"
