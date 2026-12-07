using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUCommandEncoderDescriptor</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuCommandEncoderDescriptor
{
    public WgpuChainedStruct* NextInChain;
    public WgpuStringView Label;
}
