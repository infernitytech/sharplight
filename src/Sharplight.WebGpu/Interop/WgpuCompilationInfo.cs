using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUCompilationInfo</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuCompilationInfo
{
    public WgpuChainedStruct* NextInChain;
    public nuint MessageCount;
    public WgpuCompilationMessage* Messages;
}
