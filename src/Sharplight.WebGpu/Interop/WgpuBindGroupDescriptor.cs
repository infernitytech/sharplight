using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUBindGroupDescriptor</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuBindGroupDescriptor
{
    public WgpuChainedStruct* NextInChain;
    public WgpuStringView Label;
    public nint Layout;
    public nuint EntryCount;
    public WgpuBindGroupEntry* Entries;
}
