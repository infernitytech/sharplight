#!/bin/bash
# usage: exp.sh <label> <model> [toggles...]
cd "$(dirname "$0")/../../.."
export PATH=~/.dotnet:$PATH
S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/1480
label=$1; model=$2; shift 2
t=""; for x in "$@"; do t="$t --toggle $x"; done
nice dotnet build bench/BatchBench -c Release 2>&1 | grep -E " error " | head -3
for r in 1 2; do
timeout 600 dotnet bench/BatchBench/bin/Release/net11.0/BatchBench.dll ~/models/hf/$model --provider cuda --slots 2 --ctx 4096 --batch 2048 --mixed 0+2048 --profile 0 --reps 30 --warmup 3 $t > $S/x.$label.$r.txt 2>&1
echo "$label r$r: $(grep '^| 0 | 2048' $S/x.$label.$r.txt | cut -d'|' -f6)"; grep -E "attention|Sigmoid,Mul|x→" $S/x.$label.$r.txt | grep -v "batch\[" | awk '{print "   ", $4, $5, $6, $7, $8, $9, $10}'
done
