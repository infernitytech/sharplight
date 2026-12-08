#!/bin/bash
# #1945: re-render 1392.md / 1444.md after the #1945 single-stream re-run (copy of bench/results/s1451/fedora-blackwell/render.sh with the date line updated)
set -e
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
# The line charts of 1392.md come from simple_report.py as of #1392 (291bc87e9; #1444 turned the script into bar charts): extract it with
# table.py / models.tsv next to it, point its git ancestry check at this checkout and add #1340 to its TARGETED_CHANGES (as in the current script).
R92=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1451/r1392; mkdir -p "$R92"
git show 291bc87e9:bench/s1292/simple_report.py > "$R92/simple_report.py"; git show 291bc87e9:bench/s1292/table.py > "$R92/table.py"; cp bench/s1292/models.tsv "$R92/"
python3 - "$R92/simple_report.py" "$(pwd)" <<'PY'
import sys
p, repo = sys.argv[1:]
s = open(p).read().replace('"git", "-C", HERE,', f'"git", "-C", {repo!r},')
c = 'TARGETED_CHANGES = [\n'
s = s.replace(c, c + open("bench/s1292/simple_report.py").read().split(c, 1)[1].split("\n    {\"issue\": 1332", 1)[0] + "\n")
open(p, "w").write(s)
PY
DATE="2026-12-03 / 2026-12-07 (#1293, #1342, #1343, #1351, #1369, #1451 runs of the #1292 matrix; vLLM cells and their Sharplight CUDA rows re-run in #1945)"
# 1392
H92=$(sed -n 1p docs/benchmarks/1392.md | sed 's/^# //')
[ -n "${H92_NEW:-}" ] && H92=$H92_NEW
I92=$(grep -m1 '^Charts of the #1292' docs/benchmarks/1392.md)
P92=$(grep -m1 '^> \*\*Simpler bar charts' docs/benchmarks/1392.md)
python3 "$R92/simple_report.py" bench/results/s1292 --model e4b,qwen27b --md docs/benchmarks/r1392.tmp.md --svg-dir docs/benchmarks/1392 --heading "$H92" --intro "$I92" --date "$DATE" > /dev/null
python3 - "$P92" <<'PY'
import sys
L=open('docs/benchmarks/r1392.tmp.md').read().split('\n')
assert L[1]==''
L[2:2]=[sys.argv[1],'']
s='\n'.join(L).replace('](1392/','](1392/')
open('docs/benchmarks/1392.md','w').write(s)
PY
rm docs/benchmarks/r1392.tmp.md
# 1444
H44=$(sed -n 1p docs/benchmarks/1444.md | sed 's/^# //')
I44=$(grep -m1 '^Bar-chart version of' docs/benchmarks/1444.md)
python3 bench/s1292/simple_report.py bench/results/s1292 --model e4b,qwen27b --md docs/benchmarks/1444.md --svg-dir docs/benchmarks/1444 --heading "$H44" --intro "$I44" --date "$DATE" > /dev/null
