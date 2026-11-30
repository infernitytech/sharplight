#!/bin/bash
# usage: model.sh <model> <name>   last-token logits of a ~1000-token prompt (f32 KV cache) and prefill speed, strict vs full, against the CPU
C=samples/Sharplight.Cli/bin/Release/net11.0/sharplight; O=${OUT:-/tmp/s208}; mkdir -p $O
P="$(cat bench/results/s144/prompt.txt)"
[ -f $O/$2-cpu.bin ] || $C "$1" --cpu -p "$P" --ctx 4096 --kv-type f32 --logits $O/$2-cpu.bin > $O/$2-cpu.log 2>&1
for b in vulkan cuda; do for p in strict full; do
  SHARPLIGHT_MATRIX_PRECISION=$p SHARPLIGHT_VK_DEVICES=${DEV:-0} $C "$1" --provider $b -p "$P" --ctx 4096 --kv-type f32 --logits $O/$2-$b-$p.bin > $O/$2-$b-$p.log 2>&1
  for n in 64 512 2048; do for r in 1 2; do
    SHARPLIGHT_MATRIX_PRECISION=$p SHARPLIGHT_VK_DEVICES=${DEV:-0} $C "$1" --provider $b --bench $n --ctx 2304 --batch 2048 2>&1 | grep -E "^prefill|^ *prefill|decode: best" | sed "s/^/$2 $b $p $n: /"
  done; done
done; done
${PY:-python3} - $O $2 <<'P'
import sys,numpy as np
o,n=sys.argv[1:]
r=np.fromfile(f"{o}/{n}-cpu.bin",np.float32)
for b in ("vulkan","cuda"):
    for p in ("strict","full"):
        x=np.fromfile(f"{o}/{n}-{b}-{p}.bin",np.float32); print(n,b,p,"relative rms to CPU %.2e"%(np.linalg.norm(x-r)/np.linalg.norm(r)))
P
