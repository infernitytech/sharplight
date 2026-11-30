#!/bin/bash
# usage: ab.sh out_dir main_cli_dll ; alternates main / branch per (model, T), two rounds; prints state / segpass / segfix minima and prefill.
D=$(dirname "$0"); OUT=$1; MAIN=$2; NEW=$D/../../../samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll
mkdir -p "$OUT"
us() { grep -E "$1" "$2" | head -1 | grep -oE "min +[0-9.]+ us" | grep -oE "[0-9.]+"; }
for r in 1 2; do
  for m in tiny:$HOME/models/gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q8_0.gguf 350m:$HOME/models/hf/granite-4.0-h-350m; do
    for T in 512 2048 4096 8192; do
      for b in main new; do
        f="$OUT/${m%%:*}-$b-$T-r$r.txt"; dll=$([ $b = main ] && echo "$MAIN" || echo "$NEW")
        DLL=$dll bash $D/../s205/run.sh $T "$f" "${m#*:}" > /dev/null
        pp=$(grep -E "^prefill [0-9]+ tok" "$f" | grep -oE "best [0-9]+ ms = [0-9.]+ tok/s|median of 5: [0-9.]+ ms = [0-9.]+ tok/s" | tr "\n" " ")
        echo "${m%%:*} T=$T $b r$r state=$(us delta_chunk_state "$f") segpass=$(us delta_chunk_segpass "$f") segfix=$(us delta_chunk_segfix "$f") | $pp"
      done
    done
  done
done
