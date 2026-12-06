#!/bin/bash
# Per-kernel profiles of docs/benchmarks.md section 333 (#1021): the 64-row decode step (64 sequences ~256 tokens deep, random-word
# prompts, chosen tokens fed back) and a 2,048-row prompt step (8 prompts of 256 tokens) on both engines.
# usage: [ROWS=64] profile.sh <name> <checkpoint dir> [extra s54 arguments for vLLM...]   (run from the repository root, GPU idle)
# ROWS: decode rows (= sequences) of the profiled decode step; ONLY=sl|vllm: one engine only.
# vLLM runs without FlashInfer's sampler (as bench/s16_serve.sh; it is JIT-compiled and needs nvcc).
# Sharplight: BatchBench --profile (per-launch event timing, serialized launches); vLLM: bench/s54_vllm_decode_profile.py (torch profiler).
# BB: BatchBench binary (required; BatchBench lives in the sharplight-server repository since the open-core split, #1947: bench/BatchBench there, built with
# -p:SharplightSource=local against this checkout; bench/s1452/gap.sh there sets it); OUT: output folder.
# The body is one { ... } block that bash parses before running it: bash reads a script as it goes, so editing this file (or a git
# checkout changing it) during a queued run used to make it execute from a shifted offset (#1146: "line 16: 6x8: command not found").
{
N=$1; M=$2; shift 2; R=${ROWS:-64}; O=${OUT:-bench/results/s1021/prof}; mkdir -p $O
BB=${BB:?set BB to the BatchBench binary (sharplight-server/bench/BatchBench, see its bench/README.md)}
PY=${VLLM_VENV:-$HOME/.venvs/vllm}/bin/python; export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0
[ "$ONLY" != vllm ] && $BB "$M" --provider cuda --slots 64 --ctx 512 --depth 256 --sizes $R --modes greedy --reps 20 --text \
  --profile $R --profile-mode greedy --profile-top 60 > $O/sl_${N}_decode$R.txt 2>&1
[ "$ONLY" != vllm ] && $BB "$M" --provider cuda --slots 64 --ctx 512 --batch 2048 --modes greedy --reps 10 --text --mixed 0+256x8 \
  --profile 0 --profile-top 60 > $O/sl_${N}_prompt2048.txt 2>&1
[ "$ONLY" != sl ] && $PY -I bench/s54_vllm_decode_profile.py "$M" --seqs $R --depth 256 --steps 64 --words --skip 5 --top 60 "$@" \
  > $O/vllm_${N}_decode$R.txt 2>&1
[ "$ONLY" != sl ] && $PY -I bench/s54_vllm_decode_profile.py "$M" --prefill 256 --seqs 8 --top 60 "$@" > $O/vllm_${N}_prompt2048.txt 2>&1
echo done $N
exit
}
