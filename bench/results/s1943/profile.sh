#!/bin/bash
# #1943: per-kernel profiles of the batched decode step on both engines (RTX 5090), ROWS sequences DEPTH tokens deep
# (random-word prompts, chosen tokens fed back), plus the timed step (wall / GPU) for host gaps.
# usage: ROWS=16 DEPTH=4096 profile.sh <name> <checkpoint dir> [extra s54 arguments for vLLM...]   (repository root, GPU idle)
# ONLY=sl|vllm: one engine; BB: BatchBench binary (default this checkout's Release build); OUT: output folder; SL_ARGS: extra BatchBench args.
{
N=$1; M=$2; shift 2; R=${ROWS:-16}; D=${DEPTH:-4096}; O=${OUT:-bench/results/s1943/prof}; mkdir -p $O
C=$((D + 256))
BB=${BB:-bench/BatchBench/bin/Release/net11.0/BatchBench}
PY=${VLLM_VENV:-$HOME/.venvs/vllm}/bin/python; export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0
export PATH=$HOME/.venvs/vllm/bin:/usr/local/cuda/bin:$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet
[ "$ONLY" != vllm ] && $BB "$M" --provider cuda --slots $R --ctx $C --depth $D --sizes $R --modes greedy,sampled --reps 30 --text \
  --profile $R --profile-mode greedy --profile-top 80 $SL_ARGS > $O/sl_${N}_r${R}_d${D}.txt 2>&1
[ "$ONLY" != sl ] && $PY -I bench/s54_vllm_decode_profile.py "$M" --seqs $R --depth $D --ctx $((C + 64)) --steps 64 --words --skip 5 --top 80 --gpu-util 0.9 "$@" \
  > $O/vllm_${N}_r${R}_d${D}.txt 2>&1
echo done $N $R $D
exit
}
