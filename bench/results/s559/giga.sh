#!/bin/bash
# usage: giga.sh <out> label=ENV...
cd ~/.multiclaude/workspaces/sharplight~multi/slot-1/sharplight/tests/Sharplight.Speech.Tests/bin/Release/net11.0
out=$1; shift
for arm in "$@"; do
  label=${arm%%=*}; e=$(echo ${arm#*=} | tr ',' ' ')
  env $e XMARK=ZZZ SHARPLIGHT_TEST_PROVIDER=cuda VK_DRIVER_FILES=/nonexistent.json dotnet Sharplight.Speech.Tests.dll -method '*GigaAmParityTests.EncoderMatchesReference' -showLiveOutput > /tmp/i559_giga_$label.log 2>&1
  grep -o "XX .*\|Failed: [0-9]*\|Total: .*" /tmp/i559_giga_$label.log | sed "s/^/$label /" >> $out
done
echo done >> $out
