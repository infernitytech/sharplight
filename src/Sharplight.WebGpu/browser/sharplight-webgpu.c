// Native part of Sharplight.WebGpu in browser WebAssembly (#2130, docs/notes/webgpu.md "Browser"), linked into dotnet.native.wasm
// together with emdawnwebgpu (--use-port=emdawnwebgpu) by Sharplight.WebGpu.Browser.targets. Its file name makes "sharplight-webgpu" a
// native module of the build, so the [LibraryImport("sharplight-webgpu")] declarations of WgpuApi resolve statically to emdawnwebgpu's
// webgpu.h functions (no dlopen in WebAssembly).
#include <stdint.h>

// wgpu-native's extension, imported by WgpuApi but only called when the library exports it, which WebGpuLibrary.HasExport reports
// false for in the browser; defined so the import links.
uint32_t wgpuDevicePoll(void *device, uint32_t wait, void *submissionIndex)
{
    (void)device;
    (void)wait;
    (void)submissionIndex;
    return 0;
}
