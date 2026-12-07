using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUBindGroupLayoutDescriptor</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuBindGroupLayoutDescriptor
{
    public WgpuChainedStruct* NextInChain;
    public WgpuStringView Label;
    public nuint EntryCount;
    public WgpuBindGroupLayoutEntry* Entries;
}
