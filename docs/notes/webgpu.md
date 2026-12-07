# WebGPU provider (#2093)

`src/Sharplight.WebGpu` runs the Slang SIMT kernels (the Vulkan provider's kernels) through the standard `webgpu.h` C API.
Its target is the browser (WebAssembly, #2092: emdawnwebgpu links `webgpu.h` into `dotnet.native.wasm`); on the desktop it runs over
wgpu-native or Dawn's `webgpu_dawn`. Provider name `webgpu`; not registered by `SharplightDefaults` or the hosts yet. Browser build:
see "Browser" below (#2130).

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

## Browser (#2130)

A Mono `browser-wasm` app (`Microsoft.NET.Sdk.WebAssembly`, `wasm-tools` workload, as in #2092) imports
`src/Sharplight.WebGpu/browser/Sharplight.WebGpu.Browser.targets` (NuGet consumers get it through `buildTransitive` once the package ships):

- **Linking**: `--use-port=emdawnwebgpu` (Dawn's `webgpu.h` over the browser's WebGPU, pinned by Emscripten 6.0.3; downloaded from Dawn's
  GitHub releases on the first build). `browser/sharplight-webgpu.c` is a `NativeFileReference`: its file name makes `sharplight-webgpu`
  a native module of the build, so `WgpuApi`'s `[LibraryImport("sharplight-webgpu")]` resolve statically (the generated pinvoke table);
  `WebGpuLibrary` registers no resolver and probes no export in the browser. The C file stubs `wgpuDevicePoll` (wgpu-native only).
- **Emscripten cache**: the workload's cache is frozen (`FROZEN_CACHE`), and a port needs a writable one. The targets copy it once to
  `<LocalApplicationData>/sharplight/emscripten-cache-<version>/` (`SharplightWebGpuEmscriptenCache`; on macOS `~/Library/Application Support`)
  without its `sanity.txt` (that names the toolchain's CI build path, and a mismatch makes Emscripten clear the whole cache).
- **Waiting = JSPI** (decision): Core's compute path is synchronous (`ICompiledSegment.Execute` / `GetOutput`) and the main thread
  cannot block, so instead of a Task-returning device API the build links with `-sJSPI` and lists Mono's thread-pool pump and timer tick
  (`mono_background_exec`, `mono_wasm_execute_timer`) in `JSPI_EXPORTS`. Managed code running in a thread-pool work item or timer may
  suspend in emdawnwebgpu's `wgpuInstanceWaitAny` (an async import; `WebGpuContext` uses the timed-wait path because the library has no
  `wgpuDevicePoll`) while the page keeps running. `browser/sharplight-webgpu-jspi.js` (`--pre-js`) serializes the two exports: only one
  stack may be suspended at a time (Mono's interpreter stack and the C shadow stack are LIFO). Rules for apps: **run WebGPU work on the
  thread pool** — `await Task.Run(...)` around model loads (pipeline creation pops error scopes) and device opening; Sharplight's async
  task APIs (`ITextGenerator.GenerateAsync`, `BackgroundCompute`) already run their compute there. Code entered from JavaScript directly
  (a `[JSExport]` method's synchronous part, a JS promise continuation) runs nested and must not wait for WebGPU. Needs Chrome / Edge 137+
  (JSPI shipped there); Firefox / Safari lack JSPI. Asyncify was rejected: it would instrument the whole Mono runtime.
- **Callbacks**: Mono's generated native-to-managed thunks pass a by-value struct argument (`WGPUStringView` in every request callback)
  as the address of the pointer the wasm32 C ABI passes; `WgpuCallbacks` registers variants taking `WgpuStringView*` in the browser.
- **Kernels**: Slang does not run in WebAssembly. The host precompiles the package for the browser's device profile
  (`IComputeDevice.CreateProfile()` → `DeviceProfile.ToJson()` in the browser, `PackageTools.PrecompileAsync(..., PrecompileTarget.Profile(webGpuProvider, profile))`
  on the host, code target `wgsl_sg<N>_s<slots>`); the load then finds every kernel in the package. The subgroup size and slot count must
  match the browser's adapter, so a package carries one set per target it should run on. Tint (Dawn) needs two things naga does not:
  `diagnostic(off, subgroup_uniformity);` (added by `WebGpuKernelSource` with the standard `subgroups` feature) and barriers in provably
  uniform control flow — kernels that leave early on a value loaded through an emulated pointer (read-write storage, e.g. the decode
  attention's row table) fail. `WebGpuProviderOptions.DisableUniformityAnalysis` adds `enable chromium_disable_uniformity_analysis;`,
  which Chrome accepts only with `--enable-unsafe-webgpu` (#2146 makes the kernels uniform-provable).
- **SwiftShader** (Chrome's CPU adapter, `--use-webgpu-adapter=swiftshader --enable-unsafe-swiftshader`: subgroups, size 4, profile
  `wgsl_sg4_s9`) is the test adapter (no GPU touched), but its shader compiler is slow on the emulated-pointer kernels: every pointer
  access is a switch over the slots. With two switches per narrow store (`sl_wg_store_narrow`), `rope_row` compiled for ~45 s and the
  GPU process died (`exit_code=5`; the request fails with "Instance dropped"). One switch per store fixes that. The decode attention's
  pipeline still crashes the GPU process, within seconds (#2147).

`tools/webgpu-browser/run.sh MODEL [TOKENS]` (projects not in the slnx): publishes `Sharplight.WebGpuBrowser`, reads the profile from
headless Chrome (`CHROME=<binary>`, SwiftShader unless `GPU=1`), precompiles the converted model on the host (`Sharplight.WebGpuBrowser.Host
prepare`), generates in Chrome through `ITextGenerator` and compares the ids with the host CPU (`... reference`; WebGpuLlmTests' prompt).
`serve.py` serves the page and prints the lines it POSTs to `/log`. Chrome for Testing: `chrome-mac-arm64.zip` / `chrome-linux64.zip`
from `googlechromelabs.github.io/chrome-for-testing`. Status (2026-12-07, Mac mini, Chrome 158, SwiftShader): device, subgroup probe
(dispatch + `mapAsync` readback), profile, package load and the first kernels run; generation stops at the decode attention's pipeline
(#2147); a run on a real GPU is #2148.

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
