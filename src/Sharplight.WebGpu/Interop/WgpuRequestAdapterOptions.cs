using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPURequestAdapterOptions</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuRequestAdapterOptions
{
    public WgpuChainedStruct* NextInChain;
    public WgpuFeatureLevel FeatureLevel;
    public WgpuPowerPreference PowerPreference;
    public uint ForceFallbackAdapter;
    public WgpuBackendType BackendType;
    public nint CompatibleSurface;
}
