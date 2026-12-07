using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUComputePassDescriptor</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuComputePassDescriptor
{
    public WgpuChainedStruct* NextInChain;
    public WgpuStringView Label;
    public nint TimestampWrites;
}
