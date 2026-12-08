#!/bin/bash
# #1862: bench/results/s1480/ab.sh for the RTX PRO 6000 after the open-core split (#1947): BatchBench lives in sharplight-server
# (built against this checkout with SharplightSource=local, the sibling folder ../sharplight-server).
# usage: ab.sh <label> <model> [toggles...]
cd "$(dirname "$0")/../../.."
export PATH=~/.dotnet:$PATH
S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/1862; mkdir -p $S
SRV=${SHARPLIGHT_SERVER:-../sharplight-server}
label=$1; model=$2; shift 2
t=""; for x in "$@"; do t="$t --toggle $x"; done
nice dotnet build $SRV/bench/BatchBench -c Release -p:SharplightSource=local 2>&1 | grep -E " error " | head -3
for r in 1 2; do
timeout 900 dotnet $SRV/bench/BatchBench/bin/Release/net11.0/BatchBench.dll ~/models/hf/$model --provider cuda --slots 2 --ctx 4096 --batch 2048 --mixed 0+2048 --profile 0 --reps 30 --warmup 3 $t > $S/x.$label.$r.txt 2>&1
echo "$label r$r: $(grep '^| 0 | 2048' $S/x.$label.$r.txt | cut -d'|' -f6)"; grep -E "attention|Sigmoid,Mul|x→" $S/x.$label.$r.txt | grep -v "batch\[" | awk '{print "   ", $4, $5, $6, $7, $8, $9, $10}'
done
