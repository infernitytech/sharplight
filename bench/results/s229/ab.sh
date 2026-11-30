#!/bin/bash
tiny=~/models/gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q8_0.gguf; m350=~/models/hf/granite-4.0-h-350m; q08=~/models/gguf/Qwen3.5-0.8B/Qwen3.5-0.8B-BF16.gguf; q36=~/models/gguf/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
for rep in 1 2; do for mn in tiny m350 q08 q36; do for t in 512 2048 4096 8192; do for prov in vulkan cuda; do for b in main new; do
[ $mn$prov = q36cuda ] && [ $t -gt 2048 ] && continue
D=${MAIN_REPO}/samples/Sharplight.Cli/bin/Release/net11.0; [ $b = new ] && D=${NEW_CLI}
echo "$mn T=$t $prov $b r$rep $(DLL=$D/Sharplight.Cli.dll $(dirname "$0")/run.sh $prov $t ${RAW:-/tmp}/ab-$mn-$prov-$t-$b-$rep.txt ${!mn})"
done; done; done; done; done
