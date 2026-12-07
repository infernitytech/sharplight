using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUStorageTextureBindingLayout</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuStorageTextureBindingLayout
{
    public WgpuChainedStruct* NextInChain;
    public uint Access;
    public uint Format;
    public uint ViewDimension;
}
