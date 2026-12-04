#!/bin/zsh
# usage: whisper.sh <outdir> <jfk30.wav>  (#976, as §326: Whisper large-v3-turbo Q8_0, sharplight-transcribe --repeat 5 against
# transcribe.cpp transcribe-cli --backend metal -r 5, jfk.wav (11 s) and jfk30.wav (jfk.wav three times cut to 30.0 s); two rounds)
O=${1:-/tmp/s976}; J30=${2:-/tmp/s976/jfk30.wav}; mkdir -p $O
M=~/models/whisper-gguf/handy-computer/whisper-large-v3-turbo-Q8_0.gguf
T=samples/Sharplight.Transcribe/bin/Release/net11.0/sharplight-transcribe.dll
TC=~/src/transcribe.cpp/build/bin/transcribe-cli
for r in 1 2; do for w in ~/models/audio/jfk.wav $J30; do
  echo "== round $r ${w:t} sharplight $(uptime | sed 's/.*load/load/')" >> $O/whisper.log
  dotnet $T $M $w -l en --provider metal --repeat 5 >> $O/whisper.log 2>&1
  echo "== round $r ${w:t} transcribe.cpp $(uptime | sed 's/.*load/load/')" >> $O/whisper.log
  $TC -m $M -l en --backend metal -r 5 $w >> $O/whisper.log 2>&1
done; done
