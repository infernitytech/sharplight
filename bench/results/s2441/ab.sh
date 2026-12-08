#!/bin/bash
# alternated A/B of the BatchBench greedy step: main (bb_base) vs #2441 (bb_new), RTX 4090
eval "$(~/.dotnetup/dotnetup env script --shell bash --dotnet --dotnetup)" 2>/dev/null
export SHARPLIGHT_SCRATCH=$HOME/scratch/sharplight
cd ~/scratch/2441
run() { # tag name model rows depth
  local t=$1 n=$2 m=$3 r=$4 d=$5
  ./bb_$t/BatchBench $m --provider cuda --slots $r --ctx $((d + 256)) --depth $d --sizes $r --modes greedy --reps 60 --text 2>&1 | grep "^| [0-9]" | sed "s/^/$t $n r$r /"
}
for i in 1 2 3; do
  for c in "oss $HOME/models/hfsnap/gpt-oss-20b 16 1024" "oss $HOME/models/hfsnap/gpt-oss-20b 64 1024" "q30 $HOME/models/gguf/Qwen3-30B-A3B/Qwen3-30B-A3B-Q4_K_M.gguf 16 1024" "q35 $HOME/models/gguf/Qwen3.5-0.8B/Qwen3.5-0.8B-BF16.gguf 64 1024" "e4b $HOME/models/hfsnap/gemma-4-E4B-it-FP8-dynamic 64 1024"; do
    run base $c; run new $c
  done
done
echo AB-DONE
