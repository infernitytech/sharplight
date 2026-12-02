#!/bin/zsh
# DOTNET_ROOT must point at the .NET install when the apphost cannot find it
D=~/models/gguf/gemma-4-12b-it-qat-q4_0
B=./samples/Sharplight.Cli/bin/Release/net11.0/sharplight
for r in 1 2 3; do for v in "1" "0"; do
  out=bench/results/s317-gemma4uv/logs/tm$v-$r.txt
  SHARPLIGHT_ATTN_FM_TM=$v $B $D/gemma-4-12b-it-qat-q4_0.gguf --mmproj $D/mmproj-gemma-4-12b-it-qat-q4_0.gguf --image $D/moon-912x672.png --chat -p "Describe this image." > $out 2>&1
  echo "FM_TM=$v r$r: $(grep '^prompt:' $out) | text $(grep -B1 '^prompt:' $out | head -1 | shasum | cut -c1-8)"
done; done
