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
- Pointer types named by a kernel macro or a type alias (`RAW* x;` in nonzero.slang, `STATE_T*`; #2141) → `SlPtr<SL_PTR_ELEM(RAW)>`:
  the prelude's `SL_PE_<type>` macros name the element after the preprocessor expanded the macro (`RAW=uint8_t` → `SlU8`), and
  `typealias X = T;` of an element type gets a `typealias SL_PE_X = E;` beside it. Only the library's declaration spelling is matched
  (upper-case name of 2+ characters, star attached, a declared name after it, at the start of a member / parameter / statement), so
  `T*` template parameters and `A * b` stay; a 64-bit macro type (`RAW=uint64_t`) has no element and fails in Slang.
- Integer addresses (`uint64_t(p)`, `(T*)addr`) are `slot << SL_WG_OFFSET_BITS | offset` in 32 bits (29 offset bits, 28 above 8 slots).
- `*x` → `(x)[0]` (also `*(ptr)` opening a `#define` body), casts, `nullptr` → `SlNull()` (implicit to every `SlPtr`),
  `Interlocked*` on groupshared → `Atomic<uint>`, on pointers → `sl_atomic_*`, 64-bit / 8-bit / 16-bit ints → 32-bit or marker
  element types (`SlU8`, `SlF16`, ...), `144ull` → `144u` (also in macro values), `WaveIsFirstLane` → lane == first lane
  (naga has no `subgroupElect`).
- `uniform Params p` → a read-only `ByteAddressBuffer` at binding 0, `p = buf.Load<Params>(0)` (naga's SPIR-V backend panics on
  pointers to std430 struct members, which Slang's uniform-pointer form produces).
- Lowering: `CrossWorkgroupFences = false`, code target `wgsl_sg<subgroup size>[v]_s<slots>`.

## Subgroups (#2131)

The kernels are compiled for a constant subgroup width `SG`. WebGPU can't ask for a subgroup size: webgpu.h has no
`subgroup_size_control`, and Chrome's subgroup size control is an experimental Dawn feature. `WebGpuAdapterSummary` picks one of three
modes. The `wgsl_ptr.slang` prelude implements the `Wave*` intrinsics as macros for each mode:

| Mode | When | Code target | Kernels see |
| --- | --- | --- | --- |
| native | the probe (`WebGpuContext.ProbeSubgroupSize`) measured one size and the adapter reports no range | `wgsl_sg32_s15` | WGSL's subgroup builtins |
| logical | sizes vary (measured, or `subgroupMinSize < subgroupMaxSize` reported, as browsers do) | `wgsl_sg8v_s15` (`SL_WAVE_LOGICAL=1`) | subgroups of SG = the smallest size, several per hardware subgroup |
| none | no subgroup feature | `wgsl_sg1_s15` | one-lane subgroups, no subgroup builtin is called; `subgroup_ops` is not reported |

Logical subgroups rely on hardware sizes being powers of two ≥ SG. Lane index and count are logical (`& (SG-1)`, `SG`), and
`WaveReadLaneAt` adds the group's base lane. Reductions, prefix sums and votes run the hardware operation once per logical group, with the
other groups' lanes contributing the identity (max / min: the value of that group's first active lane, from `WaveActiveBallot`). So they stay right
in divergent control flow: inactive lanes are never read. Barrier-based emulation over workgroup memory was ruled out because WGSL's uniformity
analysis rejects barriers in the divergent branches where some kernels call wave operations. When a shader does get SG-lane subgroups, the
hardware operation runs alone (one uniform branch on `subgroup_size`).

`WebGpuProviderOptions.SubgroupSize` (toggle `SHARPLIGHT_WEBGPU_SUBGROUP_SIZE`) forces a width: a power of two up to the smallest hardware
size gives logical subgroups, and 1 gives none. Use it to test the logical and none modes on a fixed-size GPU. Kernel macros name short
identifiers (`N`, `K`, `T`, ...), so everything in the prelude is `sl_` / `Sl`-prefixed.

RTX 4090, wgpu-native v29, driver 610.57 (#2131): the device has subgroups (wgpu's native feature) of 32 lanes, so it runs natively.
Only the adapter info's `subgroupMinSize` / `MaxSize` are 0. #2093 noted "no subgroups" on NVIDIA, which would now give the none mode.
Kernel suite results and decode speed per mode: [benchmarks/2131.md](../benchmarks/2131.md). One-lane subgroups decode about 2.2x slower.

`WebGpuKernelSource` post-processes the WGSL per device: drops `enable subgroups;` when subgroups come from wgpu-native's native
feature (naga rejects the directive) and wraps `subgroupShuffle*` lanes in `u32(...)` (naga rejects Slang's `i32`).

## Host side

`WebGpuSegment` allocates one buffer per `BufferDecl`; per launch the distinct buffers become slots, each bound as a window from its
lowest used offset (aligned to `minStorageBufferOffsetAlignment`, at most `maxStorageBufferBindingSize` and 2^offset bits).
Params are 256-byte blocks in one buffer; unused slots get a dummy buffer; launches of a run share one compute pass.
Not supported yet: weight streaming, sparse experts, input statistics, grids above 65,535 workgroups per axis.

## wgpu-native quirks (v29)

`wgpuInstanceWaitAny` is unimplemented (poll with `wgpuDevicePoll`), error filter `Internal` panics, subgroups only via the native
feature `0x00030021`, adapter info reports subgroup sizes 0 (the probe measures them: NVIDIA 32, lavapipe — the fallback adapter — 8).

## Testing

No WebGPU library ships with the repo. Download wgpu-native (`wgpu-linux-x86_64-release.zip` from its GitHub releases) and point
`SHARPLIGHT_WEBGPU_LIBRARY` at `libwgpu_native.so`. Tests use the fallback adapter (lavapipe, CPU; needs mesa's Vulkan lavapipe ICD) so
they never touch a GPU other sessions own; `SHARPLIGHT_WEBGPU_TEST_GPU=1` picks the real adapter. wgpu ignores `CUDA_VISIBLE_DEVICES`
and `SHARPLIGHT_VK_DEVICES`. On a multi-GPU machine, pin it to your GPU with Mesa's device-select layer:
`MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1 DRI_PRIME=pci-0000_02_00_0` (the PCI address from `nvidia-smi --query-gpu=index,pci.bus_id --format=csv`).
With it, Vulkan exposes only that GPU.

- `tests/Sharplight.WebGpu.Tests`: code generation (no library needed), interop, struct layouts, rewriter, and
  `WebGpuLlmTests` (SmolLM2-135M Q8_0 greedy vs the CPU; Vulkan on lavapipe is as far from the CPU as WebGPU).
- The Vulkan kernel suite on WebGPU: `SHARPLIGHT_TEST_PROVIDER=webgpu dotnet run --project tests/Sharplight.Vulkan.Tests -- -class "*.MatMulTests"`.
  `ElementwiseTests` Asin / Acos fail on lavapipe for the Vulkan provider too (driver precision).
