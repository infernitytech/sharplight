#!/bin/zsh
# A/B (#1583): the stream's prompt cache from the resident copy (default) vs read and uploaded per stream (SHARPLIGHT_T2W_RESIDENT_VOICE=0, #1575's
# setup; both with the conformer caches on the device), interleaved, one case per process. The measured answer is each process's second stream (after the
# test's warm-up answer), so the resident run copies the voice's caches. Needs the theory-case filter T1566_CASE of bench/results/s1566/experiment.patch
# applied to the test build.
REPO=${REPO:-$(cd "$(dirname $0)/../../.." && pwd)}
export OUT=${OUT:-$SHARPLIGHT_SCRATCH/1583} REPO
n=${1:-3}
for i in $(seq 1 $n); do
  for mode in reload resident; do
    resident=$([[ $mode == reload ]] && echo 0 || echo 1)
    $REPO/bench/results/s1566/run.sh alone-$mode-$i "Chat_answer_is_spoken_in_the_models_own_voice" T1566_CASE=True,True SHARPLIGHT_T2W_RESIDENT_VOICE=$resident
    $REPO/bench/results/s1566/run.sh beside-$mode-$i "Spoken_answer_beside_a_text_request" SHARPLIGHT_T2W_RESIDENT_VOICE=$resident
  done
done
