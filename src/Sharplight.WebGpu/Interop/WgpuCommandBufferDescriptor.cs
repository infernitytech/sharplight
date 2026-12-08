using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUCommandBufferDescriptor</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuCommandBufferDescriptor
{
    public WgpuChainedStruct* NextInChain;
    public WgpuStringView Label;
}
