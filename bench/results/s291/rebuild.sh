#!/bin/bash
# #654: conversion build time vs rebuild time (graph build + optimization) of real packages.
export PATH=~/.dotnet:$PATH
CONV=${CONV:-samples/Sharplight.Convert/bin/Release/net11.0/sharplight-convert.dll}
for m in Qwen3-8B/Qwen3-8B-Q4_K_M gemma-4-31B/gemma-4-31B-it-Q4_K_M Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-UD-Q4_K_M; do
  n=$(basename $m)
  echo "=== $n"
  nice -n 10 dotnet $CONV convert ~/models/gguf/$m.gguf $n.slm 2>&1 | grep -v "weights .*GB$"
  for i in 1 2 3; do
    nice -n 10 dotnet $CONV rebuild $n.slm -o $n-r.slm 2>&1 | grep -E "Rebuilt|Saved|optimiz|Optimiz"
  done
  rm -f $n-r.slm
done
