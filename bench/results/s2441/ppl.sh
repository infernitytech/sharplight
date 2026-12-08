#!/bin/bash
# bit-identity: PplBench logits dumps of main (base worktree) and #2441 at chunk 16 and 512
eval "$(~/.dotnetup/dotnetup env script --shell bash --dotnet --dotnetup)" 2>/dev/null
export SHARPLIGHT_SCRATCH=$HOME/scratch/sharplight
O=$HOME/scratch/2441/ppl; mkdir -p $O
TXT=$HOME/models/wikitext/wikitext-2-raw/wiki.test.raw
PB_base=${PB_base:-$HOME/scratch/2441/base/bench/PplBench/bin/Release/net11.0/PplBench}  # main worktree
PB_new=${PB_new:-bench/PplBench/bin/Release/net11.0/PplBench}  # this branch (run from the repository root)
for c in "oss $HOME/models/hfsnap/gpt-oss-20b 201088" "q30 $HOME/models/gguf/Qwen3-30B-A3B/Qwen3-30B-A3B-Q4_K_M.gguf 151936" "q35 $HOME/models/gguf/Qwen3.5-0.8B/Qwen3.5-0.8B-BF16.gguf 248320" "e4b $HOME/models/hfsnap/gemma-4-E4B-it-FP8-dynamic 262144" "q8b $HOME/models/gguf/Qwen3-8B/Qwen3-8B-Q4_K_M.gguf 151936"; do
  set -- $c; n=$1 m=$2 v=$3
  for ch in 16 512; do
    for t in base new; do
      pb=PB_$t
      ${!pb} $m --text $TXT --provider cuda --seq 512 --chunk $ch --tokens 4096 --dump $O/${t}_${n}_c$ch.f16 --dump-seqs 2 > $O/${t}_${n}_c$ch.txt 2>&1
      echo "$t $n c$ch exit $? $(grep -h 'PPL\|hash' $O/${t}_${n}_c$ch.txt | tr '\n' ' ' | cut -c1-200)"
    done
    $PB_new --compare $O/base_${n}_c$ch.f16 $O/new_${n}_c$ch.f16 --vocab $v 2>&1 | tail -3
  done
done
echo PPL-DONE
