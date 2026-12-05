#!/bin/zsh
# usage: batch.sh <batch>; builds of the old / new cache handling in $SHARPLIGHT_SCRATCH/1566/bin-{old,new}
cd "$(dirname $0)/../../.."
export SHARPLIGHT_SCRATCH=/tmp/sharplight
R=bench/results/s1566/run.sh
for i in 1 2 3; do
  for v in old new; do
    export BIN=$SHARPLIGHT_SCRATCH/1566/bin-$v
    $R b$1-$v-alone1-$i Chat_answer_is_spoken_in_the_models_own_voice T1566_CASE=True,True
    $R b$1-$v-alone2-$i Spoken_answer_beside_a_text_request T1566_OTHER=1
    $R b$1-$v-share07-$i Spoken_answer_beside_a_text_request
    $R b$1-$v-share09-$i Spoken_answer_beside_a_text_request SHARPLIGHT_SPOKEN_FIRST_AUDIO_SHARE=0.9 SHARPLIGHT_SPOKEN_FIRST_AUDIO_HOLD_MS=2000
  done
done
echo BATCH DONE
