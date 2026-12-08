# #2460: wgpu's barrier rules for compute dispatches (wgpu-native v29, Vulkan backend)

`wgbarriers.c` (behind [docs/benchmarks/2460.md](../../docs/benchmarks/2460.md)) records 100 batches of three "member" dispatches (each
reads one shared buffer read-only and writes a buffer of its own) and a "combiner" (reads the three outputs, writes the shared buffer),
in variants that show when wgpu-native puts a `vkCmdPipelineBarrier` between two dispatches. Count the barriers with bench/s2292's
layer (`BL_COUNT=1`). Not part of a build:

```bash
gcc -O2 -I $WGPU_DIR/include -o $SHARPLIGHT_SCRATCH/2460/wgbarriers bench/s2460/wgbarriers.c -L $WGPU_DIR/lib -lwgpu_native -Wl,-rpath,$WGPU_DIR/lib
VK_LAYER_PATH=$SHARPLIGHT_SCRATCH/2292 VK_INSTANCE_LAYERS=VK_LAYER_SL_trace BL_COUNT=1 $SHARPLIGHT_SCRATCH/2460/wgbarriers <variant 0-4>
```

What it shows: wgpu tracks each buffer's state per compute pass and skips the barrier before a dispatch only when every buffer the
dispatch binds is either new to the pass or read-only both before and now. Read-write to read-write always gets a barrier, and so
does every change of state. A buffer's first use in a pass takes its transition in a separate command buffer before the pass.
