namespace Sharplight.WebGpu.Interop;

/// <summary>Severity of a shader compilation message. Values from <c>webgpu.h</c>.</summary>
internal enum WgpuCompilationMessageType
{
    Error = 0x00000001,
    Warning = 0x00000002,
    Info = 0x00000003,
}
