using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUShaderModuleDescriptor</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuShaderModuleDescriptor
{
    public WgpuChainedStruct* NextInChain;
    public WgpuStringView Label;
}
