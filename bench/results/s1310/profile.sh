#!/bin/zsh
# #1310: per-kind GPU time of one 2,048-row E4B prompt pass (SHARPLIGHT_MTL_PROFILE=1: every launch in its own command buffer; the
# per-launch rows are summed by kind, layer numbers folded). usage: bench/results/s1310/profile.sh <model.gguf> [rows shown]
cd "${SHARPLIGHT_REPO:-$(git rev-parse --show-toplevel)}"
export DOTNET_ROOT=${DOTNET_ROOT:-$HOME/Library/Application Support/dotnetup/dotnet}
SHARPLIGHT_MTL_PROFILE=1 SHARPLIGHT_PROFILE_TOP=5000 samples/Sharplight.Cli/bin/Release/net11.0/sharplight "$1" --provider metal --bench 2048 \
  --ctx 2176 --batch 2048 2>&1 | awk '/prefill T=2048 profile/{f=1;next} /decode x64 profile/{f=0} f' | python3 -c "
import sys,re,collections
d=collections.defaultdict(lambda:[0,0]); tot=0
for l in sys.stdin:
  m=re.match(r'\s*([\d.]+) ms\s+[\d.]+%\s+(\d+)x\s+min\s+[\d.]+ us\s+(.*)',l)
  if not m: continue
  ms,c,k=float(m[1]),int(m[2]),m[3]; tot+=ms
  k=re.sub(r'layers\.\d+\.','L.',k); k=re.sub(r'(matmul|mul)_\d+',r'\1',k); k=re.sub(r'_\d+','',k)
  d[k][0]+=ms; d[k][1]+=c
print(f'GPU time {tot:.1f} ms')
for k,v in sorted(d.items(),key=lambda x:-x[1][0])[:int(sys.argv[1]) if len(sys.argv)>1 else 30]: print(f'{v[0]:9.2f} ms {v[1]:5d}x  {k}')
" ${2:-30}
