#!/bin/zsh
# #1478: single-sequence decode (Sharplight.Cli --bench, no profiling) with the new single-form wave target (default) against the
# configured 1024 target (SHARPLIGHT_ATTN_DECODE_CFG=1024,128,64[,2]), interleaved.
# usage: single.sh <model.gguf> <label> <old-cfg> <depths> [rounds]
CLI=$SHARPLIGHT_REPO/samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll
M=$1; L=$2; OLD=SHARPLIGHT_ATTN_DECODE_CFG=$3; DEPTHS=(${=4}); ROUNDS=${5:-1}
for r in $(seq $ROUNDS); do
  for d in $DEPTHS; do
    for v in NEW=1 $OLD; do
      printf "%s r=%s d=%s %s load %s: " $L $r $d $v "$(sysctl -n vm.loadavg | awk '{print $2}')"
      env $v dotnet $CLI $M --provider metal --ctx $((d + 1024)) --bench $d 2>&1 | grep -E "^prefill|rror|xception" | sed 's/ | prefill median.*//'
    done
  done
done
