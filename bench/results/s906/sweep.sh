#!/usr/bin/env bash
# usage: [PREC=..] [B=1] [M=model.json] sweep.sh <env|-> ...   per-kernel min µs of each configuration side by side (#906)
set -u
d=$(dirname "$0"); out=${SHARPLIGHT_SCRATCH:-/tmp}/906-sweep; mkdir -p $out; files=()
for e in "$@"; do
  f=$out/$(echo "$e" | tr ',=/' '__-').txt; files+=("$f")
  envs=(); [ "$e" != "-" ] && IFS=';' read -ra envs <<< "$e"
  "$d/prof.sh" "${envs[@]}" > "$f"
done
python3 - "${files[@]}" <<'PY'
import sys,re
cols=[];keys=[]
for f in sys.argv[1:]:
    t=open(f).read().splitlines(); d={}
    for l in t[2:]:
        m=re.match(r'\s*([\d.]+) ms\s+[\d.]+%\s+(\d+)x\s+min\s+([\d.]+) us\s+(.*?) T=\d+',l)
        if m:
            k=re.sub(r' (gemm|reduce) ',' ',m.group(4)).replace(' channels-last','')
            k=re.sub(r'(conv_cl|conv_splitk_reduce)$','',k).strip()
            d[k]=d.get(k,0)+float(m.group(1))*1000
            if k not in keys: keys.append(k)
    cols.append((t[0],d))
for f,(h,_) in zip(sys.argv[1:],cols): print(f.split('/')[-1], h)
for k in keys:
    if 'conv_dw' in k or 'matvec' in k: continue
    print(' '.join('%6.1f'%c[1].get(k,0) for c in cols), k[:80])
PY
