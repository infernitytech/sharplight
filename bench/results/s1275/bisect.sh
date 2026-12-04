#!/bin/bash
dotnet build bench/PplBench -c Release > /tmp/sharplight/s1275/bisect_build.log 2>&1 || exit 125
r=$(timeout 1200 bench/PplBench/bin/Release/net11.0/PplBench ~/models/hfsnap/Qwen3-30B-A3B-NVFP4 --text ~/data/wikitext2_test.txt --provider cuda --seq 2048 --chunk 1024 --tokens 8192 2>&1 | grep predictions)
echo "$(git log -1 --format=%h) $r" >> /tmp/sharplight/s1275/bisect.log
echo "$r" | grep -q "PPL 9.3491" && exit 0
echo "$r" | grep -q "PPL" && exit 1
exit 125
