#!/bin/bash
# usage: run.sh [out dir]  -> builds prefetch_chain.cu variants with nvcc (sm_120) and runs the sweeps of benchmarks section 261.
# Each line: arm settings, step time (min / median us) of the plain graph and the prefetch graph, alternated per launch, 380 launches each.
set -e
here=$(cd "$(dirname "$0")" && pwd); out=${1:-/tmp/s261}; mkdir -p "$out"
nv() { /usr/local/cuda/bin/nvcc -O3 -gencode arch=compute_120,code=sm_120 "$@" "$here/prefetch_chain.cu"; }
nv -DATT_KB=256 -o "$out/detached"; nv -DATT_KB=256 -DLINE -o "$out/line"
nv -DATT_KB=256 -DJOIN=1 -o "$out/join1"; nv -DATT_KB=256 -DFORK=2 -DJOIN=2 -o "$out/join2"
echo "== detached side stream (joins at the next layer), bulk prefetch: blocks x fraction"
for b in 1 2 4 8; do for f in 0 0.1 0.25 0.5 1.0; do "$out/detached" $b $f; done; done
echo "== detached, prefetch.global.L2::evict_last per 128-byte line"
for b in 4 16 82; do for f in 0.25 1.0; do "$out/line" $b $f; done; done
echo "== joined before the attention (prefetch in the batch's level) / before o_proj (in the attention's level)"
for b in 1 4; do for f in 0.1 0.25 0.5; do "$out/join1" $b $f; "$out/join2" $b $f; done; done
echo "== nsys, detached, 1 block, 25 %"
nsys profile --cuda-graph-trace=node -t cuda -o "$out/pk" -f true "$out/detached" 1 0.25 >/dev/null 2>&1
nsys export -t sqlite -f true -o "$out/pk.sqlite" "$out/pk.nsys-rep" >/dev/null 2>&1
python3 "$here/split.py" "$out/pk.sqlite"
