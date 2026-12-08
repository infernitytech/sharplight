#!/bin/bash
# #1986: the #1961 harness (bench/results/s1961/harness, built by mk.sh base / sk) on the RTX PRO 6000 — sustained µs and output hash per
# GEMM, variant and row count (GEMMS: the harness binaries, default "o dn qkv gu qkv128"). usage: sweep.sh <out> [variants] [rows]; NOCHECK=1 skips the 64-row CPU reference (hashes are still printed).
H=$(cd "$(dirname "$0")/../s1961/harness" && pwd); OUT=$1; VS=${2:-"base sk"}; ROWS=${3:-"1024 1536 2048 3072 4096 6144 8192"}
export NOCHECK=${NOCHECK:-1}
for T in $ROWS; do for g in ${GEMMS:-o dn qkv gu qkv128}; do for v in $VS; do
  [ -x "$H/${g}_$v" ] || continue
  r=$("$H/${g}_$v" "$T" 30 2>&1); h=$(grep -o 'yhash [0-9a-f]*' <<< "$r" | cut -d' ' -f2); s=$(grep -o 'sustained [0-9.]*' <<< "$r" | cut -d' ' -f2)
  c=$(grep -o 'clk [0-9]*' <<< "$r" | cut -d' ' -f2); w=$(grep -o 'avg [0-9]* W' <<< "$r" | cut -d' ' -f2)
  echo "$T $g $v $s $h clk=$c W=$w" | tee -a "$OUT"
done; done; done
