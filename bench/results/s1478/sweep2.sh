#!/bin/zsh
# #1478: decode attention split target sweep on Metal (single decode form), per-layer attention from SHARPLIGHT_MTL_PROFILE.
# usage: sweep.sh <model.gguf> <label> <cfg-suffix> <depths> <targets> [rounds]
#   cfg-suffix: ",128,64" (head size < 256) or ",128,64,2" (head size >= 256: the default's two rows per batch)
#   targets: "def 96 192 ..." (def = SHARPLIGHT_ATTN_DECODE_CFG unset)
# prints: label depth target attn_us_mean_of_min(T=1) gpu_ms_best decode_median
CLI=$SHARPLIGHT_REPO/samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll
M=$1; L=$2; SUF=$3; DEPTHS=(${=4}); TARGETS=(${=5}); ROUNDS=${6:-1}
for r in $(seq $ROUNDS); do
  for d in $DEPTHS; do
    for t in $TARGETS; do
      if [[ $t == def ]]; then E=(NEW=1); else E=(SHARPLIGHT_ATTN_DECODE_CFG=$t$SUF); fi
      out=$(env $E SHARPLIGHT_MTL_PROFILE=1 SHARPLIGHT_PROFILE_TOP=400 dotnet $CLI $M --provider metal --ctx $((d + 1024)) --bench $d 2>&1)
      [[ -n $RAW ]] && print -r -- "$out" > $RAW/$L-d$d-t$t-r$r.txt
      attn=$(print -r -- "$out" | awk '/attention .*T=1,R=1/ { for (i = 1; i <= NF; i++) if ($i == "min") { s += $(i+1); n++ } } END { if (n) printf "%.1f/%d", s / n, n }')
      gpu=$(print -r -- "$out" | sed -n 's/.*GPU ms\/step: best \([0-9.]*\).*/\1/p')
      dec=$(print -r -- "$out" | sed -n 's/.*decode: best [0-9.]*, median \([0-9.]*\).*/\1/p')
      echo "$L r=$r d=$d t=$t attn_us=$attn gpu_ms=$gpu dec_med=$dec load=$(sysctl -n vm.loadavg | awk '{print $2}')"
    done
  done
done
