namespace Sharplight.WebGpu.Interop;

/// <summary>Class of a captured error. Values from <c>webgpu.h</c>.</summary>
internal enum WgpuErrorType
{
    NoError = 0x00000001,
    Validation = 0x00000002,
    OutOfMemory = 0x00000003,
    Internal = 0x00000004,
    Unknown = 0x00000005,
}
