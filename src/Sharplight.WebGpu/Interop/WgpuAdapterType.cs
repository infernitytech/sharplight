namespace Sharplight.WebGpu.Interop;

/// <summary>Kind of adapter. Values from <c>webgpu.h</c>.</summary>
internal enum WgpuAdapterType
{
    DiscreteGPU = 0x00000001,
    IntegratedGPU = 0x00000002,
    CPU = 0x00000003,
    Unknown = 0x00000004,
}
