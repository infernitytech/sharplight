#!/bin/bash
# GEMM + reduce min µs of BenchTests.MatMulPrefill per shape and row count, split-K (SHARPLIGHT_NATIVE_F16_NARROW=0) vs the estimate (#1283).
# RLIST="128 2048" SHAPES="5120,96" TYPES=f16 bench/results/s1283/sweep.sh | sort -k3,3n -k4,4 -s
for r in ${RLIST:-128 512 1024 2048 4096 8192}; do for x in 0 auto; do
if [ $x = auto ]; then unset SHARPLIGHT_NATIVE_F16_NARROW; else export SHARPLIGHT_NATIVE_F16_NARROW=$x; fi
ROWS=$r TYPES=${TYPES:-f16} SHAPES="${SHAPES:-5120,96;1024,32;5120,128;2048,32;5120,64;4096,48}" "$(dirname "$0")/bench.sh" | python3 -c '
import sys,re
acc=0; forms=set()
for l in sys.stdin:
    m=re.search(r"min\s+([\d.]+) us\s+(.*)",l)
    if m and "to_f16" not in m.group(2):
        acc+=float(m.group(1)); forms.add("narrow" if "narrow" in l else "split")
    b=re.search(r"BENCH matmul (\S+) T=(\d+) (\S+)",l)
    if b: print(f"{b.group(1)} rows {b.group(2):>5} {b.group(3):>10} '$x' {acc:7.1f} us {sorted(forms)}"); acc=0; forms=set()
'
done; done
