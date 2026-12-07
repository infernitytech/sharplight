namespace Sharplight.WebGpu.Interop;

/// <summary>Feature level requested for an adapter. Values from <c>webgpu.h</c>.</summary>
internal enum WgpuFeatureLevel
{
    Undefined = 0x00000000,
    Compatibility = 0x00000001,
    Core = 0x00000002,
}
