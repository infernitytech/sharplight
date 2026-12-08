using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUComputePipelineDescriptor</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuComputePipelineDescriptor
{
    public WgpuChainedStruct* NextInChain;
    public WgpuStringView Label;
    public nint Layout;
    public WgpuComputeState Compute;
}
