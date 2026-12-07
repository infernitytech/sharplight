using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUShaderSourceWGSL</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuShaderSourceWGSL
{
    public WgpuChainedStruct Chain;
    public WgpuStringView Code;
}
