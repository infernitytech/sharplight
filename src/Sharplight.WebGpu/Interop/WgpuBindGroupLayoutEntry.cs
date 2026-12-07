using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUBindGroupLayoutEntry</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuBindGroupLayoutEntry
{
    public WgpuChainedStruct* NextInChain;
    public uint Binding;
    public WgpuShaderStage Visibility;
    public uint BindingArraySize;
    public WgpuBufferBindingLayout Buffer;
    public WgpuSamplerBindingLayout Sampler;
    public WgpuTextureBindingLayout Texture;
    public WgpuStorageTextureBindingLayout StorageTexture;
}
