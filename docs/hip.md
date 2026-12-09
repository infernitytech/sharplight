# HIP provider (AMD GPUs, in development)

`Sharplight.Hip` is the start of a native execution provider for AMD GPUs over ROCm's HIP runtime (#2065). AMD GPUs run models on the
**Vulkan provider**; the HIP provider is not published as a package yet and does not run models.

What it does so far:

- lists the AMD GPUs the HIP runtime (ROCm 6 / 7 on Linux, the HIP SDK on Windows) sees, with their gfx architecture
  (`HipProvider.GetDevices()`), and reports itself unavailable with the reason (`CheckAvailability()`);
- compiles models for RDNA GPUs (Radeon RX 6000 / 7000 / 9000, Radeon PRO W7000, Ryzen AI Max iGPUs; wave32 architectures gfx10, gfx11,
  gfx12) and AMD Instinct GPUs (MI210 / MI250X gfx90a, MI300A / MI300X / MI325X gfx942, MI350X / MI355X gfx950; wave64, #2034) into AMD
  GPU code objects with hiprtc, without a GPU: `CompilePortableAsync` with a profile from `CreateKnownProfile("rx-7900-xtx")` or
  `CreateKnownProfile("mi300x")` (known models: `HipProvider.KnownDevices`).

Libraries are searched in `HipProviderOptions.RuntimeDirectory` (or `SHARPLIGHT_HIP_RUNTIME_DIR`), `$ROCM_PATH/lib`, `/opt/rocm/lib`
(Windows: `%HIP_PATH%\bin`), then the system's library path. Kernels compile in up to `HipProviderOptions.CompileProcesses` worker processes (`sharplight-hiprtc`,
shipped next to the library on Linux; default half the logical processors, 0 compiles in the host process), since hiprtc compiles one
kernel at a time per process (#2399). `SHARPLIGHT_HIP_DUMP_SOURCE=dir` writes every kernel's HIP C++ and code object.

On Instinct GPUs the kernels run by default as two 32-lane halves per wavefront. `DeviceOptions.SubgroupSize = 64` (in
`PortableCompilationRequest.DeviceOptions`, or a profile with `subgroupSize` 64) lowers them for the whole 64-lane wavefront instead
(#2077); compiled, not yet measured on an Instinct GPU, so 32 stays the default.

Matrix cores: on RDNA 3 / 4 (gfx11 / gfx12) the GEMM, attention and convolution kernels compile to the WMMA instructions (f16, bf16, int8;
#2076), on Instinct (gfx908 / gfx90a / gfx942 / gfx950) to the MFMA instructions (#2392) when lowered for the default 32-lane subgroups;
64-lane subgroups keep the SIMT kernels. Compiled, not yet measured on an AMD GPU.

Planned: running models (#2075).
