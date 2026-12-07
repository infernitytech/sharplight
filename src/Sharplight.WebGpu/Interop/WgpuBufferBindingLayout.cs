using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUBufferBindingLayout</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuBufferBindingLayout
{
    public WgpuChainedStruct* NextInChain;
    public WgpuBufferBindingType Type;
    public uint HasDynamicOffset;
    public ulong MinBindingSize;
}
