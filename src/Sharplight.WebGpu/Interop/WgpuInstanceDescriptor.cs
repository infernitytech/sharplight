using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUInstanceDescriptor</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuInstanceDescriptor
{
    public WgpuChainedStruct* NextInChain;
    public nuint RequiredFeatureCount;
    public WgpuInstanceFeatureName* RequiredFeatures;
    public WgpuInstanceLimits* RequiredLimits;
}
