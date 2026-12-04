#!/bin/bash
# Before committing results (docs/notes/serving.md): bench/sanitize_results.py (home paths, user name, gpu.txt process lines), and in
# the nvidia-smi pmon files every process that is not a measured engine becomes "other" (the desktop's apps show up there).
# usage: bench/s1452/scrub.sh <results dir>
D=${1:?results dir}
python3 "$(dirname "$0")/../sanitize_results.py" "$D"
find "$D" -name '*.pmon.txt' -o -name '*.before.txt' | while read -r f; do
  awk '/^#/ || NF < 10 { print; next } { if ($10 !~ /^(sharplight|VLLM|vllm|python|llama-server)/) $10 = "other"; print }' "$f" > "$f.tmp" && mv "$f.tmp" "$f"
done
