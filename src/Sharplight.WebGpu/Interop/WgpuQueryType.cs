namespace Sharplight.WebGpu.Interop;

/// <summary>Kind of a query set. Values from <c>webgpu.h</c>.</summary>
internal enum WgpuQueryType
{
    Occlusion = 0x00000001,
    Timestamp = 0x00000002,
}
