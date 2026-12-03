#!/bin/bash
# §355 (#936): cold-file loads with the early Metal prefault off / on, interleaved. Usage: ab.sh <dir with llama8b.slm gemma12b.slm>
# Build rd first: clang -O2 -o rd rd.c (rd evict <file>: msync(MS_INVALIDATE) on a mapping of it, then prints the resident share).
HERE="$(cd "$(dirname "$0")" && pwd)"; DIR=${1:-.}
CLI=${CLI:-$HERE/../../../samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll}
for r in 1 2 3 4; do
 for m in llama8b gemma12b; do
  for v in 0 1; do
   "$HERE/rd" evict "$DIR/$m.slm" >/dev/null
   s=$(python3 -c 'import time;print(time.time())')
   SHARPLIGHT_MTL_PREFAULT_EARLY=$v SHARPLIGHT_LOAD_TIMING=1 dotnet "$CLI" "$DIR/$m.slm" -p hi -n 1 > /dev/null 2> "$DIR/err.txt"
   e=$(python3 -c "import time;print(f'{time.time()-$s:.2f}')")
   echo "$r $m early=$v total ${e}s | $(grep -o 'lower segment 0: [0-9]* ms' "$DIR/err.txt" | head -1) | $(grep -o 'prefault [0-9]* ms.*wrap 0' "$DIR/err.txt" | head -1)"
  done
 done
done
