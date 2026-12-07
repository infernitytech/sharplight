using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUSamplerBindingLayout</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuSamplerBindingLayout
{
    public WgpuChainedStruct* NextInChain;
    public uint Type;
}
