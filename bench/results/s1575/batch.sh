#!/bin/zsh
# A/B (#1575): host caches (DEVICE_FLOW=0) vs device flow, interleaved, one case per process. Needs the theory-case filter T1566_CASE of bench/results/s1566/experiment.patch applied to the test build.
REPO=${REPO:-$(cd "$(dirname $0)/../../.." && pwd)}
export OUT=${OUT:-$SHARPLIGHT_SCRATCH/1575} REPO
n=${1:-3}
for i in $(seq 1 $n); do
  for mode in host device; do
    flow=$([[ $mode == host ]] && echo 0 || echo 1)
    $REPO/bench/results/s1566/run.sh alone-$mode-$i "Chat_answer_is_spoken_in_the_models_own_voice" T1566_CASE=True,True SHARPLIGHT_T2W_DEVICE_FLOW=$flow
    $REPO/bench/results/s1566/run.sh beside-$mode-$i "Spoken_answer_beside_a_text_request" SHARPLIGHT_T2W_DEVICE_FLOW=$flow
  done
done
