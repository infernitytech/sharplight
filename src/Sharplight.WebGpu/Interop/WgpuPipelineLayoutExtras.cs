using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>
/// Mirror of wgpu-native's <c>WGPUPipelineLayoutExtras</c> (<c>wgpu.h</c>), chained to <see cref="WgpuPipelineLayoutDescriptor"/>: wgpu-native v29
/// takes a layout's immediate data size from here (it ignores the standard <see cref="WgpuPipelineLayoutDescriptor.ImmediateSize"/>).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
internal struct WgpuPipelineLayoutExtras
{
    public WgpuChainedStruct Chain;
    public uint ImmediateDataSize;
}
