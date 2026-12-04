#!/bin/zsh
# #1463: load / prepare / first and warm request of sharplight-transcribe per speech model, --warm-up off vs on, interleaved per round.
# usage: first-request.sh [rounds]   env STORES="1 0" (SHARPLIGHT_MTL_ARCHIVE_STORE values), SPEECH_GGUF, AUDIO, DLL.
# Build first: dotnet build samples/Sharplight.Transcribe -c Release
D=${DLL:-$(dirname $0)/../../../samples/Sharplight.Transcribe/bin/Release/net11.0/sharplight-transcribe.dll}
for r in $(seq 1 ${1:-1}); do
for m in canary-180m-flash-Q8_0 canary-1b-v2-Q8_0 parakeet-ultra-Q8_0 whisper-large-v3-turbo-Q8_0; do
  for store in ${STORES:-1}; do
    for w in off on; do
      out=$(SHARPLIGHT_MTL_ARCHIVE_STORE=$store dotnet $D ${SPEECH_GGUF:-$HOME/models/speech-gguf}/$m.gguf ${AUDIO:-$HOME/models/audio/jfk.wav} --provider metal --repeat 3 --warm-up $w 2>&1 >/dev/null)
      load=$(echo "$out" | grep -o 'Loaded in [0-9.]*' | awk '{print $3}')
      prep=$(echo "$out" | grep -o 'in [0-9.]* s\.$' | head -1 | awk '{print $2}')
      runs=$(echo "$out" | grep -o 'audio in [0-9.]*' | awk '{printf "%s ", $3}')
      echo "r$r $m store=$store warmup=$w load=$load prepare=$prep runs=[$runs]"
    done
  done
done
done
