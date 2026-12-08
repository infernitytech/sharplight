using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUBufferDescriptor</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuBufferDescriptor
{
    public WgpuChainedStruct* NextInChain;
    public WgpuStringView Label;
    public WgpuBufferUsage Usage;
    public ulong Size;
    public uint MappedAtCreation;
}
