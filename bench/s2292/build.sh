#!/usr/bin/env bash
# Builds the #2292 diagnostic layer and microbenchmark into $OUT (default: $SHARPLIGHT_SCRATCH/2292).
#   VULKAN_INCLUDE  folder holding vulkan/vulkan.h and vulkan/vk_layer.h (e.g. the LunarG SDK's x86_64/include)
#   WGPU_DIR        a wgpu-native release (include/webgpu/{webgpu,wgpu}.h, lib/libwgpu_native.so)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${OUT:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/2292}"
mkdir -p "$out"
if [[ -n "${VULKAN_INCLUDE:-}" ]]; then
  gcc -O2 -shared -fPIC -I "$VULKAN_INCLUDE" -o "$out/libvk_trace_layer.so" "$here/vk_trace_layer.c"
  cp "$here/vk_trace_layer.json" "$out/"
  echo "layer: VK_LAYER_PATH=$out VK_INSTANCE_LAYERS=VK_LAYER_SL_trace"
  gcc -O2 -I "$VULKAN_INCLUDE" -o "$out/kbench" "$here/kbench.c" -l:libvulkan.so.1
  echo "kernel benchmark: $out/kbench <wg|vk> <module.spv> <entry> <workgroups> <parameters> [launches] [copies] [barrier]"
fi
if [[ -n "${WGPU_DIR:-}" ]]; then
  gcc -O2 -I "$WGPU_DIR/include" -o "$out/wgmicro" "$here/wgmicro.c" -L "$WGPU_DIR/lib" -lwgpu_native -Wl,-rpath,"$WGPU_DIR/lib"
  echo "microbenchmark: $out/wgmicro [dispatches] [repeats] [workgroups]"
fi
