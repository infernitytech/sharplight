#!/bin/bash
# usage: shapes.sh <prefix> [-D...]: the Qwen3.8-27B AWQ-INT4 shapes (gu = dual gate / up with q8_1 rows only, dn, in = [5120 → 16384]
# (the in-projection 10240 + 6144 as one product), o = [6144 → 5120], qkv = [5120 → 14336] (12288 + 1024 + 1024 as one product))
p=$1; shift
./build.sh bin/${p}gu 5120 17408 -DMQN_DUAL=1 -DMQN_Y8=2 "$@" > /dev/null &
./build.sh bin/${p}dn 17408 5120 "$@" > /dev/null &
./build.sh bin/${p}in 5120 16384 "$@" > /dev/null &
./build.sh bin/${p}o 6144 5120 "$@" > /dev/null &
./build.sh bin/${p}qkv 5120 14336 "$@" > /dev/null &
wait
