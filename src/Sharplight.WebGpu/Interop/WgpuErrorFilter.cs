namespace Sharplight.WebGpu.Interop;

/// <summary>Error class an error scope captures. Values from <c>webgpu.h</c>.</summary>
internal enum WgpuErrorFilter
{
    Validation = 0x00000001,
    OutOfMemory = 0x00000002,
    Internal = 0x00000003,
}
