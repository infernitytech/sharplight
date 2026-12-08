using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUQuerySetDescriptor</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuQuerySetDescriptor
{
    public WgpuChainedStruct* NextInChain;
    public WgpuStringView Label;
    public WgpuQueryType Type;
    public uint Count;
}
