# #2292: where WebGPU's per-dispatch time goes (wgpu-native v29, Vulkan backend)

Tools behind [docs/benchmarks/2292.md](../../docs/benchmarks/2292.md). Neither is part of a build; `build.sh` compiles them with gcc.

- `vk_trace_layer.c` (+ `vk_trace_layer.json`): a Vulkan layer between the application and the driver. It works for wgpu-native's
  Vulkan backend and for the Vulkan provider alike. It can rewrite or drop compute barriers (`BL_MODE`), force a barrier before every
  dispatch (`BL_FORCE=1`), turn robustness off (`BL_NOROBUST`), dump / replace SPIR-V modules (`BL_DUMP`, `BL_SUBST`), and put
  timestamps around every command buffer (`BL_TIMELINE=1`). The last one gives the GPU span, busy and idle time per decode step of
  WebGPU, whose `--bench` prints no GPU time, and (#2460) the dispatches and the barriers between two dispatches of each step.
  `BL_GAP_US=n` (#2461) splits the timeline's clusters at GPU gaps above n µs instead of 40, for steps whose GPU waits longer for the host.
  `BL_COUNT=1` prints the totals per destroyed device and at exit (wgpu-native never destroys its device). The header comment lists
  the switches. Per kernel (#2462, [docs/benchmarks/2462.md](../../docs/benchmarks/2462.md)): `BL_MODULES=1` (with `BL_COUNT`) counts the
  dispatches per shader module (its `BL_DUMP` hash and entry point), `BL_SKIP=<hash>,...` drops a module's dispatches (with `BL_MODE=3`
  the busy time that goes away is that kernel's share of the barrier-free GPU time), and `BL_STATS=1` prints the driver's statistics
  of every compute pipeline (NVIDIA: registers, binary size, shared memory). The Vulkan provider creates cached pipelines from pipeline
  binaries, without shader modules: run it with `SHARPLIGHT_VK_PIPELINE_CACHE=off` for these switches. Slang names the parameter
  struct of each module (`OpName ...Params`), and `SHARPLIGHT_VK_LIST_LAUNCHES=1` / `SHARPLIGHT_WEBGPU_LIST_LAUNCHES=1` name the launches. Needs the Vulkan headers (LunarG SDK `include/`, or a checkout of KhronosGroup/Vulkan-Headers).
- `wgmicro.c`: chains of 400 small dispatches in one compute pass through wgpu-native, timed with pass timestamps. Variants: a
  barrier before each dispatch (one read-write buffer) or none (a buffer per dispatch), a bind group per dispatch, parameters from a
  storage buffer or as immediates. Needs a wgpu-native release (`include/webgpu/wgpu.h`, `lib/libwgpu_native.so`).

```bash
VULKAN_INCLUDE=<sdk>/x86_64/include WGPU_DIR=<wgpu-native release> bench/s2292/build.sh   # into $SHARPLIGHT_SCRATCH/2292
# pin wgpu to one GPU (docs/notes/webgpu.md "Testing"), then:
VK_LAYER_PATH=$SHARPLIGHT_SCRATCH/2292 VK_INSTANCE_LAYERS=VK_LAYER_SL_trace BL_TIMELINE=1 \
  sharplight <model> --provider webgpu --bench 16 --ctx 512 --batch 128 | grep '\[tl\] cluster'
VK_LAYER_PATH=... VK_INSTANCE_LAYERS=VK_LAYER_SL_trace BL_FORCE=1 sharplight <model> --provider vulkan --bench 16 ...
$SHARPLIGHT_SCRATCH/2292/wgmicro 400 31
```

`VK_INSTANCE_LAYERS=VK_LAYER_LUNARG_api_dump` (LunarG SDK) shows the commands wgpu records: one `vkCmdPipelineBarrier` with buffer
barriers before every dispatch, plus `vkCmdBindDescriptorSets`.
