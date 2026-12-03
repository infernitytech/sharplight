#!/usr/bin/env bash
# #634: `sharplight --bench 512` of the NativeAOT CLI against the JIT build on one GPU (CUDA and Vulkan), cold and warm kernel cache.
# aot_vs_jit.sh AOT_DIR JIT_DIR OUT_DIR MODEL... ; AOT_DIR from `dotnet publish samples/Sharplight.Cli -c Release -r linux-x64
# -p:PublishAot=true`, JIT_DIR from the same without PublishAot (framework-dependent). Pin Vulkan to the CUDA device with SHARPLIGHT_VK_DEVICES.
# Each (model, provider) runs cold (new SHARPLIGHT_COMPILATION_CACHE) then twice warm, AOT and JIT interleaved; prints one TSV row per run.
set -euo pipefail
aot="$1" jit="$2" out="$3"; shift 3
mkdir -p "$out"
printf 'model\tprovider\tbuild\trun\twall_s\tcompile_ms\tprefill_tok_s\tdecode_tok_s\n'
for model in "$@"; do
  name="$(basename "$model" .gguf)"
  for provider in cuda vulkan; do
    for build in aot jit; do rm -rf "$out/cache-$name-$provider-$build"; done
    for run in cold warm1 warm2; do
      for build in aot jit; do
        exe="$aot/sharplight"; [[ "$build" == jit ]] && exe="$jit/Sharplight.Cli"
        log="$out/$name-$provider-$build-$run.log"
        start=$(date +%s.%N)
        SHARPLIGHT_COMPILATION_CACHE="$out/cache-$name-$provider-$build" "$exe" "$model" --provider "$provider" --bench 512 > "$log" 2>&1
        end=$(date +%s.%N)
        compile="$(sed -nE "s/^Compiled 'decode'.* in ([0-9]+) ms.*/\1/p" "$log" | head -n1)"
        prefill="$(sed -nE 's/.*prefill median of 5: [0-9.]+ ms = ([0-9.]+) tok\/s.*/\1/p' "$log" | head -n1)"
        decode="$(sed -nE 's/.*decode: best [0-9.]+, median ([0-9.]+).*/\1/p' "$log" | head -n1)"
        printf '%s\t%s\t%s\t%s\t%.1f\t%s\t%s\t%s\n' "$name" "$provider" "$build" "$run" "$(echo "$end - $start" | bc)" "$compile" "$prefill" "$decode"
      done
    done
  done
done
