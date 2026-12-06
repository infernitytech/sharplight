cd "$(git rev-parse --show-toplevel)"
W=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/1975; rm -f $W/*.f16; mkdir -p $W
P='<|turn>user
Write a Wikipedia article.<turn|>
<|turn>model
<|channel>thought
<channel|>'
B=bench/PplBench/bin/Release/net11.0/PplBench
M=${MODEL:-~/models/s1292/gemma-4-E4B-it-NVFP4}
T=${TEXT:-wiki.test.raw}   # wikitext-2-raw test split
for kv in default f16 f8e4m3_b32 f8e4m3; do
  a=(); [ $kv != default ] && a=(--kv-type $kv)
  echo "== prompt $kv"; $B $M --text $T --provider cuda --seq 512 --tokens 4096 --score-from 256 --bos 1 --prefix "$P" --dump $W/p-$kv.f16 --dump-seqs 8 "${a[@]}" 2>&1 | grep -E "^8 seq|argmax"
  echo "== decode $kv"; $B $M --text $T --provider cuda --seq 512 --tokens 1024 --chunk 1 --score-from 256 --bos 1 --prefix "$P" --dump $W/d-$kv.f16 --dump-seqs 2 "${a[@]}" 2>&1 | grep -E "^2 seq|argmax"
done
for kv in default f8e4m3_b32 f8e4m3; do
  echo "== KL prompt f16 || $kv"; $B --compare $W/p-f16.f16 $W/p-$kv.f16 --vocab 262144 --seq 512 --score-from 256
  echo "== KL decode f16 || $kv"; $B --compare $W/d-f16.f16 $W/d-$kv.f16 --vocab 262144 --seq 512 --score-from 256
done
