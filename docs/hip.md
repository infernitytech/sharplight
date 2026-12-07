# HIP provider (AMD GPUs, in development)

`Sharplight.Hip` is the start of a native execution provider for AMD GPUs over ROCm's HIP runtime (#2065). AMD GPUs run models on the
**Vulkan provider**; the HIP provider is not published as a package yet and does not run models.

What it does so far:

- lists the AMD GPUs the HIP runtime (ROCm 6 / 7 on Linux, the HIP SDK on Windows) sees, with their gfx architecture
  (`HipProvider.GetDevices()`), and reports itself unavailable with the reason (`CheckAvailability()`);
- compiles models for RDNA GPUs (Radeon RX 6000 / 7000 / 9000, Radeon PRO W7000, Ryzen AI Max iGPUs; wave32 architectures gfx10, gfx11,
  gfx12) into AMD GPU code objects with hiprtc, without a GPU: `CompilePortableAsync` with a profile from `CreateKnownProfile("rx-7900-xtx")`
  (known models: `HipProvider.KnownDevices`).

Libraries are searched in `HipProviderOptions.RuntimeDirectory` (or `SHARPLIGHT_HIP_RUNTIME_DIR`), `$ROCM_PATH/lib`, `/opt/rocm/lib`
(Windows: `%HIP_PATH%\bin`), then the system's library path. `SHARPLIGHT_HIP_DUMP_SOURCE=dir` writes every kernel's HIP C++ and code object.

Planned: running models (#2075), matrix cores through WMMA (#2076), Instinct / CDNA GPUs with 64-lane wavefronts (#2077).
