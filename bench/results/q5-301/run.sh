#!/bin/bash
# usage: b301.sh <build dir> <isa or ''>
M=${MODEL:-qwen2.5-0.5b-instruct-q4_k_m.gguf}
export SHARPLIGHT_CPU_THREADS=4 SHARPLIGHT_CPU_PROFILE=min
[ -n "$2" ] && export SHARPLIGHT_CPU_ISA=$2
taskset -c 12-15 dotnet $1/Sharplight.Cli.dll $M --cpu --bench 512 2>&1
