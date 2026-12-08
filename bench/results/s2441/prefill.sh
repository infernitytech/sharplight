#!/bin/bash
# alternated prefill A/B: PplBench --prefill-only (2,048-token contexts in 512-row steps, last row's logits only), main vs #2441
eval "$(~/.dotnetup/dotnetup env script --shell bash --dotnet --dotnetup)" 2>/dev/null
export SHARPLIGHT_SCRATCH=$HOME/scratch/sharplight
TXT=$HOME/models/wikitext/wikitext-2-raw/wiki.test.raw
PB_base=${PB_base:-$HOME/scratch/2441/base/bench/PplBench/bin/Release/net11.0/PplBench}
PB_new=${PB_new:-bench/PplBench/bin/Release/net11.0/PplBench}  # this branch (run from the repository root)
for i in 1 2 3; do
  for c in "oss $HOME/models/hfsnap/gpt-oss-20b" "q30 $HOME/models/gguf/Qwen3-30B-A3B/Qwen3-30B-A3B-Q4_K_M.gguf" "q35 $HOME/models/gguf/Qwen3.5-0.8B/Qwen3.5-0.8B-BF16.gguf" "e4b $HOME/models/hfsnap/gemma-4-E4B-it-FP8-dynamic"; do
    set -- $c
    for t in base new; do pb=PB_$t; echo "$t $1 $(${!pb} $2 --text $TXT --provider cuda --seq 2048 --chunk 512 --tokens 16384 --prefill-only 2>&1 | grep 'step ms')"; done
  done
done
echo PF-DONE
