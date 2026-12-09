# #2292: where WebGPU's per-dispatch time goes (wgpu-native v29, Vulkan backend)

Tools behind [docs/benchmarks/2292.md](../../docs/benchmarks/2292.md) (and 2460-2462, 2483). None is part of a build; `build.sh` compiles them with gcc.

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
  `BL_MEM=1` (#2483) prints every `vkAllocateMemory` (size, memory type, dedicated or not), `BL_MEM=2` also every buffer bound to it
  (size, usage, offset). The timeline times replayed command buffers too (#2543, [docs/benchmarks/2543.md](../../docs/benchmarks/2543.md)):
  the Vulkan provider records its step once and replays it, so before a command buffer is submitted again the layer copies its
  previous submission's timestamps into a per-submission log (waiting for that submission if it still runs). Both providers are
  measured the same way now: only submissions to compute queues are timed (not the Vulkan provider's transfer-queue downloads); with
  one command buffer per step use the default `BL_GAP_US`. `BL_SEQ=n` prints the first n recorded dispatches (module hash, entry
  point, workgroups) to map module hashes to launches for `BL_SKIP` on either provider.
- `kbench.c` (#2483): one SPIR-V module (a `BL_DUMP` file of either provider) dispatched N times in a row over fresh weight copies
  (DRAM, not L2), with or without a barrier between launches, timed with timestamps: the kernel's own throughput / latency outside a
  model step. `wg` mode binds storage buffers and pushes the immediates as wgpu-native does (bind group per launch, robust buffer
  access on), `vk` mode pushes buffer device addresses as the Vulkan provider does. The parameter list names the words in order
  (`x,w1,w2,y,1` = x pointer, two weight slots, output pointer, one 32-bit word); `KB_WEIGHT_BYTES` sets the bytes per weight slot,
  `KB_ALT=1` switches between two pipelines at every launch.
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
# one kernel alone (#2483): WebGPU's and the Vulkan provider's dual gate / up matvec of SmolLM2-135M (384 workgroups), 200 launches
$SHARPLIGHT_SCRATCH/2292/kbench wg <dump>/357f66c856fb628d.spv matvec 384 x,w1,w2,y,1 200 100 [1 = barriers]
$SHARPLIGHT_SCRATCH/2292/kbench vk <dump>/4cc8add500f7393b.spv main 384 x,w1,w2,y,1 200 100
```

`VK_INSTANCE_LAYERS=VK_LAYER_LUNARG_api_dump` (LunarG SDK) shows the commands wgpu records: one `vkCmdPipelineBarrier` with buffer
barriers before every dispatch, plus `vkCmdBindDescriptorSets`.
