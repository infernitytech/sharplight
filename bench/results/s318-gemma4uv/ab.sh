#!/bin/zsh
# DOTNET_ROOT must point at the .NET install when the apphost cannot find it
D=~/models/gguf/gemma-4-12b-it-qat-q4_0
B=./samples/Sharplight.Cli/bin/Release/net11.0/sharplight
one() { # $1 = old|new, $2 = round
  local out=bench/results/s318-gemma4uv/logs/$1-$2.txt
  if [[ $1 == old ]]; then SHARPLIGHT_ATTN_LOOKAHEAD_FLASH=0 $B $D/gemma-4-12b-it-qat-q4_0.gguf --mmproj $D/mmproj-gemma-4-12b-it-qat-q4_0.gguf --image $D/moon-912x672.png --chat -p "Describe this image." > $out 2>&1
  else $B $D/gemma-4-12b-it-qat-q4_0.gguf --mmproj $D/mmproj-gemma-4-12b-it-qat-q4_0.gguf --image $D/moon-912x672.png --chat -p "Describe this image." > $out 2>&1; fi
  echo "$1 r$2: $(grep '^prompt:' $out) | $(grep '^images:' $out) | text $(grep -B1 '^prompt:' $out | head -1 | shasum | cut -c1-8)"
}
one old 0; one new 0   # warm-up
for r in 1 2 3 4 5 6; do
  if (( r % 2 )); then one old $r; one new $r; else one new $r; one old $r; fi
done
