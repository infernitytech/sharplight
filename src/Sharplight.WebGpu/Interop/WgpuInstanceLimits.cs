using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUInstanceLimits</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuInstanceLimits
{
    public WgpuChainedStruct* NextInChain;
    public nuint TimedWaitAnyMaxCount;
}
