#!/usr/bin/env bash
# A/B of the SiLU formulation (#376): gate / up of Qwen3-0.6B Q8_0 prefill (cpu-profile T>1), two builds alternating.
# usage: ab.sh <base Sharplight.Cli.dll> <new Sharplight.Cli.dll> <model.gguf> [reps] [cores]
set -u
base=$1; new=$2; model=$3; reps=${4:-3}; cores=${5:-8-11}
for rep in $(seq "$reps"); do
  for mode in avx512 avx2 f32; do
    for build in base new; do
      dll=$base; [ "$build" = new ] && dll=$new
      env=(SHARPLIGHT_CPU_THREADS=4 SHARPLIGHT_CPU_PROFILE=1)
      case $mode in
        avx2) env+=(SHARPLIGHT_CPU_ISA=avx2) ;;
        f32) env+=(SHARPLIGHT_CPU_INT_GEMM=0) ;;
      esac
      out=$(env "${env[@]}" taskset -c "$cores" dotnet "$dll" "$model" --cpu --bench 512 2>&1)
      echo "$out" | awk -v b="$build" -v m="$mode" -v r="$rep" '
        /cpu profile T>1/ { p = 1 } /cpu profile T=1/ { p = 0 }
        p && /MatMul.Q8_0 3072x1024\+Silu/ { g = $3 } p && /MatMul.Q8_0 3072x1024 / { u = $3 }
        /^prefill 512/ { t = $0; sub(/.*prefill median of 5: [0-9.]+ ms = /, "", t); sub(/ tok\/s.*/, "", t) }
        END { printf "%s\t%s\t%s\t%.1f\t%.1f\t%+.1f\t%.3f\t%s\n", r, m, b, g, u, g - u, g / u, t }'
    done
  done
done
