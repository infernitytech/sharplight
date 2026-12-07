using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUComputeState</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuComputeState
{
    public WgpuChainedStruct* NextInChain;
    public nint Module;
    public WgpuStringView EntryPoint;
    public nuint ConstantCount;
    public nint Constants;
}
