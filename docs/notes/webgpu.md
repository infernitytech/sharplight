# WebGPU provider (#2093)

`src/Sharplight.WebGpu` runs the Slang SIMT kernels (the Vulkan provider's kernels) through the standard `webgpu.h` C API.
Its target is the browser (WebAssembly, #2092: emdawnwebgpu links `webgpu.h` into `dotnet.native.wasm`); on the desktop it runs over
wgpu-native or Dawn's `webgpu_dawn`. Provider name `webgpu`; not registered by `SharplightDefaults` or the hosts yet.

## Kernels: pointers emulated in WGSL

WGSL has no buffer pointers, so `WgslSourceRewriter` (Sharplight.Shaders) rewrites the kernel library textually before Slang's `wgsl`
target compiles it (`KernelLibrary.ExtractWgsl`, cache folder `<hash>-wgsl-rewrite-N`; bump `WgslSourceRewriter.Version` on any
rewrite or prelude change):

- `T*` → `SlPtr<E>` (`Kernels/wgsl_ptr.slang`): `{slot, byte offset}`, 8 bytes like a Vulkan device address, so `Params` layouts
  are unchanged. Slot k is binding `1+k`, a `RWStructuredBuffer<Atomic<uint>>`; every access is a relaxed atomic word access (narrow
  stores are atomic and / or), dispatched over the slot with a `switch` (`SL_WG_SWITCH`).
- Integer addresses (`uint64_t(p)`, `(T*)addr`) are `slot << SL_WG_OFFSET_BITS | offset` in 32 bits (29 offset bits, 28 above 8 slots).
- `*x` → `(x)[0]` (also `*(ptr)` opening a `#define` body), casts, `nullptr` → `SlNull()` (implicit to every `SlPtr`),
  `Interlocked*` on groupshared → `Atomic<uint>`, on pointers → `sl_atomic_*`, 64-bit / 8-bit / 16-bit ints → 32-bit or marker
  element types (`SlU8`, `SlF16`, ...), `144ull` → `144u` (also in macro values), `WaveIsFirstLane` → lane == first lane
  (naga has no `subgroupElect`).
- `uniform Params p` → a read-only `ByteAddressBuffer` at binding 0, `p = buf.Load<Params>(0)` (naga's SPIR-V backend panics on
  pointers to std430 struct members, which Slang's uniform-pointer form produces).
- Lowering: `CrossWorkgroupFences = false`, code target `wgsl_sg<subgroup size>_s<slots>`.

`WebGpuKernelSource` post-processes the WGSL per device: drops `enable subgroups;` when subgroups come from wgpu-native's native
feature (naga rejects the directive) and wraps `subgroupShuffle*` lanes in `u32(...)` (naga rejects Slang's `i32`).

## Host side

`WebGpuSegment` allocates one buffer per `BufferDecl`; per launch the distinct buffers become slots, each bound as a window from its
lowest used offset (aligned to `minStorageBufferOffsetAlignment`, at most `maxStorageBufferBindingSize` and 2^offset bits).
Params are 256-byte blocks in one buffer; unused slots get a dummy buffer; launches of a run share one compute pass.
The device needs subgroups of one fixed size (`WebGpuContext.ProbeSubgroupSize` measures min / max): otherwise the adapter is
reported unsupported. Not supported yet: weight streaming, sparse experts, input statistics, grids above 65,535 workgroups per axis.

## wgpu-native quirks (v29)

`wgpuInstanceWaitAny` is unimplemented (poll with `wgpuDevicePoll`), error filter `Internal` panics, subgroups only via the native
feature `0x00030021`, NVIDIA's Vulkan adapter reports no subgroups at all, lavapipe (the fallback adapter) has subgroup size 8.

## Testing

No WebGPU library ships with the repo. Download wgpu-native (`wgpu-linux-x86_64-release.zip` from its GitHub releases) and point
`SHARPLIGHT_WEBGPU_LIBRARY` at `libwgpu_native.so`. Tests use the fallback adapter (lavapipe, CPU; needs mesa's Vulkan lavapipe ICD) so
they never touch a GPU other sessions own; `SHARPLIGHT_WEBGPU_TEST_GPU=1` picks the real adapter.

- `tests/Sharplight.WebGpu.Tests`: code generation (no library needed), interop, struct layouts, rewriter, and
  `WebGpuLlmTests` (SmolLM2-135M Q8_0 greedy vs the CPU; Vulkan on lavapipe is as far from the CPU as WebGPU).
- The Vulkan kernel suite on WebGPU: `SHARPLIGHT_TEST_PROVIDER=webgpu dotnet run --project tests/Sharplight.Vulkan.Tests -- -class "*.MatMulTests"`.
  `ElementwiseTests` Asin / Acos fail on lavapipe for the Vulkan provider too (driver precision).
