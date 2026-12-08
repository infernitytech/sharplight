using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>
/// Mirror of wgpu-native's <c>WGPUNativeLimits</c> (<c>wgpu.h</c>), chained to <see cref="WgpuLimits"/>: wgpu-native v29 reports and takes the
/// immediate data size here (the standard <see cref="WgpuLimits.MaxImmediateSize"/> stays undefined).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
internal struct WgpuNativeLimits
{
    public WgpuChainedStruct Chain;
    public uint MaxImmediateSize;
    public uint MaxNonSamplerBindings;
    public uint MaxBindingArrayElementsPerShaderStage;
}
