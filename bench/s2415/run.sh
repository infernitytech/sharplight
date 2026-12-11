#!/usr/bin/env bash
# issue #2415: sustained 64-row decode steps of Qwen3.8-27B-NVFP4 (CUDA) at the RTX PRO 6000 Max-Q's 300 W cap, one conv window variant per run.
# Usage: bench/s2415/run.sh <tag> [VAR=VALUE ...]   (VAR=VALUE pairs go into the environment of BatchBench, e.g. SHARPLIGHT_RECURRENT_STATE=bf16)
# Runs BatchBench --sizes 64 --modes greedy --reps $REPS (default 1000, ~33 s at the cap) followed by 20 profiled steps, under the NVML sampler
# (bench/s73_clock_sampler.py, 20 ms). Writes bench/results/s2415/raw/<tag>.{log,csv,steps.csv}.
set -euo pipefail
tag=$1; shift
here=$(cd "$(dirname "$0")/../.." && pwd)
server=${SHARPLIGHT_SERVER:-$here/../sharplight-server}
model=${MODEL:-$HOME/models/s1292/Qwen3.8-27B-NVFP4}
py=${PYTHON:-$HOME/.venvs/vllm/bin/python}
out=$here/bench/results/s2415/raw
reps=${REPS:-1000}
rm -f "$out/$tag.steps.csv"
env "$@" "$py" "$here/bench/s73_clock_sampler.py" --gpu "${NVML_GPU:-0}" --interval 0.02 --busy 200 --out "$out/$tag.csv" -- \
  dotnet "$server/bench/BatchBench/bin/Release/net11.0/BatchBench.dll" "$model" --provider cuda --slots 64 --ctx 2048 --depth 256 \
  --sizes 64 --modes greedy --reps "$reps" --profile 64 --profile-mode greedy --profile-top 60 --dump-steps "$out/$tag.steps.csv" \
  > "$out/$tag.log" 2>&1
grep -E "^\| 64|conv1d|delta_rule |GPU time|profile scale|sampler" "$out/$tag.log" || true
